import torch
from mmengine.evaluator import BaseMetric
from mmpretrain.registry import METRICS


@METRICS.register_module()
class VOCLossMetric(BaseMetric):

    def process(self, data_batch, data_samples):
        for sample in data_samples:
            loss = sample['val_loss']

            if isinstance(loss, torch.Tensor):
                loss = loss.detach().cpu().item()

            self.results.append({
                'loss': float(loss)
            })

    def compute_metrics(self, results):
        total_loss = sum(item['loss'] for item in results)
        num_samples = len(results)

        return {
            'val_loss': total_loss / num_samples
        }