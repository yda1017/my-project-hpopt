import torch

from mmpretrain.registry import MODELS
from .image import ImageClassifier


@MODELS.register_module()
class VOCImageClassifier(ImageClassifier):

    def val_step(self, data):
        """Validation step with loss calculation."""

        data = self.data_preprocessor(data, training=False)

        inputs = data['inputs']
        data_samples = data['data_samples']

        # Loss計算
        losses = self(inputs, data_samples, mode='loss')

        loss_value = sum(
            value.mean() for value in losses.values()
            if isinstance(value, torch.Tensor)
        )

        # 正解ラベルを保持した状態で予測
        predictions = self(
            inputs,
            data_samples=data_samples,
            mode='predict'
        )

        # Validation Lossを格納
        for sample in predictions:
            sample.set_field(
                loss_value.detach().cpu(),
                'val_loss'
            )

        return predictions