import os
import torch
import onnxruntime as ort


class Base:
    def __init__(self, args, model, input_dict, output_names, device):
        self.args = args
        model.eval()
        self.model = model.to(device)
        self.input_dict = self.to_device(input_dict, device)
        self.output_names = output_names

    def pytorch_inference(self):
        """
        pytorch for inference
        """
        with torch.no_grad():
            output = self.model(input_ids=self.input_dict['input_ids'],
                                attention_mask=self.input_dict['attention_mask'])
        return output

    def save_onnx(self, opset_version=11, dynamic=True):
        """
        Convert the default pytorch weight file to onnx format

        :param opset_version: The version of the
                    `default (ai.onnx) opset <https://github.com/onnx/onnx/blob/master/docs/Operators.md>`_
                    to target. Must be >= 7 and <= 16.
        :param dynamic: y default the exported model will have the shapes of all input and output tensors
                    set to exactly match those given in ``args``
        :return: .onnx weight
        """
        if dynamic:
            dynamic_axes = {}
            for input_name in self.input_dict.keys():
                dynamic_axes[input_name] = {0: 'batch_size'}
            for output_name in self.output_names:
                dynamic_axes[output_name] = {0: 'batch_size'}
        else:
            dynamic_axes = None

        torch.onnx.export(self.model,
                          tuple(self.input_dict.values()),
                          os.path.join(self.args.save_path, self.args.onnx_name),
                          opset_version=opset_version,
                          do_constant_folding=True,
                          input_names=list(self.input_dict.keys()),
                          output_names=self.output_names,
                          dynamic_axes=dynamic_axes)

    def onnx_inference(self):
        """
        onnx_runtime for inference
        """
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        providers_ = ort.get_available_providers()

        if 'CUDAExecutionProvider' in providers_:
            provider = 'CUDAExecutionProvider'
        elif 'TensorrtExecutionProvider' in providers_:
            provider = 'TensorrtExecutionProvider'
        elif 'CPUExecutionProvider' in providers_:
            provider = 'CPUExecutionProvider'
        else:
            raise ValueError(f'No suitable driver found, please check onnxruntime version,'
                             f' onnxruntime version is {ort.__version__}')

        onnx_session = ort.InferenceSession(os.path.join(self.args.save_path, self.args.onnx_name),
                                            sess_options=options,
                                            providers=[provider])

        result = onnx_session.run(
            output_names=self.output_names,
            input_feed={k: v.cpu().numpy() for k, v in self.input_dict.items()})
        return result

    @staticmethod
    def to_numpy(tensor):
        return tensor.numpy()

    @staticmethod
    def to_device(inputs, device):
        return {k: v.to(device) for k, v in inputs.items()}

