"""Soft-target occupancy loss for OccMixUp.

``OccMixUp`` returns two hard label grids and one blend weight.  The mixed
target at voxel ``v`` is the 18-class distribution

    t(v) = lam * onehot(y_a(v)) + (1 - lam) * onehot(y_b(v))

(empty is class 17, so every voxel has a target).  This class computes the
class-weighted cross entropy of that distribution without materialising it:

    N = sum_v [ p_a(v) w(y_a) (-log q_a) + p_b(v) w(y_b) (-log q_b) ]
    D = sum_v [ p_a(v) w(y_a)      + p_b(v) w(y_b)                ]
    CE = N / D,          p_a = lam * mask_a,  p_b = (1 - lam) * mask_b

For uniform ``w`` and ``mask_a = mask_b = 1`` this is exactly
``lam * CE(q, y_a) + (1 - lam) * CE(q, y_b)``; with the repository's
non-uniform class weights the explicit normaliser ``D`` is required to match
the soft-target cross entropy, and the expression above does.

Lovasz-Softmax is not defined for soft targets.  By default this loss applies
it to both hard labels and blends the two scalars with the same ``lam``; the
``dominant`` option keeps only the heavier label when the extra pass is too
expensive.  The geometric/semantic SCaL losses and focal/dice variants are
rejected at construction time because they would need a separate derivation.

When ``metas`` does not contain ``occ_label_other`` (validation, or any config
that does not enable OccMixUp) the class delegates to ``OccupancyLoss`` and is
numerically identical to it.
"""

import torch
import torch.nn.functional as F

from . import OPENOCC_LOSS
from .occupancy_loss import OccupancyLoss
from .utils.lovasz_softmax import lovasz_softmax


@OPENOCC_LOSS.register_module()
class MixUpOccupancyLoss(OccupancyLoss):
    """``OccupancyLoss`` with the soft-target path used by OccMixUp."""

    def __init__(self, lovasz_mixup_mode='weighted', **kwargs):
        unsupported = []
        if kwargs.get('use_focal_loss', False):
            unsupported.append('use_focal_loss=True')
        if kwargs.get('use_dice_loss', False):
            unsupported.append('use_dice_loss=True')
        if kwargs.get('use_sem_geo_scal_loss', True):
            unsupported.append('use_sem_geo_scal_loss=True')
        if kwargs.get('ignore_empty', False):
            unsupported.append('ignore_empty=True')
        if not kwargs.get('lovasz_use_softmax', True):
            unsupported.append('lovasz_use_softmax=False')
        if unsupported:
            raise NotImplementedError(
                'MixUpOccupancyLoss only implements the CE + Lovasz path of '
                'OccupancyLoss; unsupported options: ' + ', '.join(unsupported) +
                '. Disable them or extend the soft-target formulation first.')
        if lovasz_mixup_mode not in ('weighted', 'dominant'):
            raise ValueError(
                'lovasz_mixup_mode must be weighted or dominant, got '
                f'{lovasz_mixup_mode}')
        super().__init__(**kwargs)
        self.lovasz_mixup_mode = lovasz_mixup_mode
        # ``metas`` is already part of the training loop's loss inputs; the
        # two hard labels travel there instead of through the head, so the
        # head and Gaussian representation stay untouched.
        self.input_dict = {
            'pred_occ': 'pred_occ',
            'sampled_xyz': 'sampled_xyz',
            'sampled_label': 'sampled_label',
            'occ_mask': 'occ_mask',
            'metas': 'metas',
        }

    def _mixup_inputs(self, sampled_label, occ_mask, metas):
        label_a = sampled_label.reshape(1, -1).long()
        label_b = metas['occ_label_other'].reshape(1, -1).long()
        if label_a.shape != label_b.shape:
            raise ValueError(
                'OccMixUp label grids disagree: '
                f'{tuple(label_a.shape)} vs {tuple(label_b.shape)}')
        if occ_mask is not None:
            mask_a = occ_mask.reshape(1, -1).bool()
        else:
            mask_a = torch.ones_like(label_a, dtype=torch.bool)
        mask_b = metas.get('occ_loss_mask_other')
        mask_b = (mask_a if mask_b is None
                  else mask_b.reshape(1, -1).bool())
        lam = float(metas['mix_lambda'].detach().reshape(-1)[0].item())
        return label_a, label_b, mask_a, mask_b, lam

    def loss_voxel(self, pred_occ, sampled_xyz, sampled_label, occ_mask=None,
                   metas=None):
        if (metas is None or 'occ_label_other' not in metas
                or 'mix_lambda' not in metas):
            return super().loss_voxel(
                pred_occ, sampled_xyz, sampled_label, occ_mask=occ_mask)

        label_a, label_b, mask_a, mask_b, lam = self._mixup_inputs(
            sampled_label, occ_mask, metas)
        if lam >= 1.0 - 1e-6:
            return super().loss_voxel(
                pred_occ, sampled_xyz, sampled_label, occ_mask=occ_mask)

        num_classes = self.class_weights.shape[0]
        valid_a = (label_a >= 0) & (label_a < num_classes)
        valid_b = (label_b >= 0) & (label_b < num_classes)
        mask_a = mask_a & valid_a
        mask_b = mask_b & valid_b
        label_a = torch.where(valid_a, label_a, torch.zeros_like(label_a))
        label_b = torch.where(valid_b, label_b, torch.zeros_like(label_b))

        p_a = lam * mask_a.to(torch.float32)
        p_b = (1.0 - lam) * mask_b.to(torch.float32)

        tot_loss = 0.
        for semantics in pred_occ:
            if semantics.dim() == 2:
                semantics = semantics[None]
            if semantics.shape[-1] != label_a.shape[-1]:
                raise ValueError(
                    'Prediction/label voxel count mismatch: '
                    f'{semantics.shape[-1]} vs {label_a.shape[-1]}')
            with torch.autocast(device_type=semantics.device.type,
                                enabled=False):
                ce = self._soft_ce(semantics, label_a, label_b, p_a, p_b)
                loss = self.loss_voxel_ce_weight * ce
                if self.use_lovasz_loss:
                    lovasz = self._mixed_lovasz(
                        semantics, label_a, label_b, p_a, p_b, lam)
                    loss = loss + self.loss_voxel_lovasz_weight * lovasz
            tot_loss = tot_loss + loss

        return tot_loss / len(pred_occ)

    def _soft_ce(self, semantics, label_a, label_b, p_a, p_b):
        weights = self.class_weights.to(
            device=semantics.device, dtype=torch.float32)
        logq = F.log_softmax(semantics.float(), dim=1)
        logq_a = logq.gather(1, label_a[:, None, :]).squeeze(1)
        logq_b = logq.gather(1, label_b[:, None, :]).squeeze(1)
        w_a = weights[label_a]
        w_b = weights[label_b]
        numerator = (p_a * w_a * (-logq_a) + p_b * w_b * (-logq_b)).sum()
        denominator = (p_a * w_a + p_b * w_b).sum().clamp_min(1e-8)
        return numerator / denominator

    def _mixed_lovasz(self, semantics, label_a, label_b, p_a, p_b, lam):
        probs = torch.softmax(semantics.float(), dim=1)
        # [1, C, N] -> [N, C] to match lovasz_softmax's flattened contract.
        probs = probs.transpose(1, 2).flatten(0, 1)
        labels_a = label_a.reshape(-1)
        labels_b = label_b.reshape(-1)
        keep_a = p_a.reshape(-1) > 0
        keep_b = p_b.reshape(-1) > 0

        def lovasz_on(keep, labels):
            if not bool(keep.any()):
                return semantics.sum() * 0.
            return lovasz_softmax(probs[keep], labels[keep],
                                  ignore=self.lovasz_ignore)

        if self.lovasz_mixup_mode == 'dominant':
            return lovasz_on(keep_a if lam >= 0.5 else keep_b,
                             labels_a if lam >= 0.5 else labels_b)
        lovasz_a = lovasz_on(keep_a, labels_a)
        lovasz_b = lovasz_on(keep_b, labels_b)
        return lam * lovasz_a + (1.0 - lam) * lovasz_b
