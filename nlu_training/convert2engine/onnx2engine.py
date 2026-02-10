import os
import tensorrt as trt
from .base import Base
from .tensorrt_inference import inference
from .builder import builder


class Onnx2Engine(Base):
    def __init__(self, args, model, input_dict, output_names, device):
        super(Onnx2Engine, self).__init__(args, model, input_dict, output_names, device)

    def build_engine(self):
        """
        :return: Model's engine file for tensorrt inference
        """
        trt_logger = trt.Logger(trt.Logger.WARNING)

        """Takes an ONNX file and creates a TensorRT engine to run inference with"""
        EXPLICIT_BATCH = [] if trt.__version__[0] < '7' else [
            1 << (int)(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)]
        with trt.Builder(trt_logger) as builder,\
                builder.create_network(*EXPLICIT_BATCH) as network,\
                trt.OnnxParser(network, trt_logger) as parser:

            builder.max_batch_size = self.args.max_batch_size
            config = builder.create_builder_config()
            config.max_workspace_size = 1 << 30  # work space
            if self.args.fp16:
                config.set_flag(trt.BuilderFlag.FP16)

            onnx_file_path = os.path.join(self.args.save_path, self.args.onnx_name)

            print('Loading ONNX file from path {}...'.format(onnx_file_path))
            with open(onnx_file_path, 'rb') as model:
                print('Beginning ONNX file parsing')
                if not parser.parse(model.read()):
                    print('ERROR: Failed to parse the ONNX file.')
                    for error in range(parser.num_errors):
                        print(parser.get_error(error))
                    return None

            print('Completed parsing of ONNX file')

            # dynamic batch_size
            print("===> using dynamic shapes!")

            inputs = [network.get_input(i) for i in range(network.num_inputs)]

            for batch_size in sorted(self.args.batch_sizes):
                if len(self.args.sequence_lengths) == 1:
                    profile = builder.create_optimization_profile()
                    min_shape = (1, self.args.sequence_lengths[0])
                    shape = (batch_size, self.args.sequence_lengths[0])
                    for inp in inputs:
                        profile.set_shape(inp.name, min=min_shape, opt=shape, max=shape)
                    config.add_optimization_profile(profile)
                else:
                    for sequence_length in sorted(self.args.sequence_lengths):
                        profile = builder.create_optimization_profile()
                        min_shape = (1, sequence_length)
                        shape = (batch_size, sequence_length)
                        for inp in inputs:
                            profile.set_shape(inp.name, min=min_shape, opt=shape, max=shape)
                        config.add_optimization_profile(profile)

            # for layer in network:
            #     # print(layer.precision, layer.name, type(layer.precision))
            #     if 'layer.3' in layer.name:
            #         layer.precision = trt.float32

            engine = builder.build_engine(network, config)
            buf = engine.serialize()
            with open(os.path.join(self.args.save_path, self.args.engine_name), 'wb') as f:
                f.write(buf)

    def __call__(self, tensorrt_inference=True):
        """
        :param tensorrt_inference: if tensorrt_inference is True, pycuda must be installed
        """
        pytorch_output = self.pytorch_inference()

        if not os.path.exists(os.path.join(self.args.save_path, self.args.onnx_name)):
            self.save_onnx(opset_version=11, dynamic=True)
        onnx_output = self.onnx_inference()

        if not os.path.exists(os.path.join(self.args.save_path, self.args.engine_name)):
            if self.args.builder:
                builder(args_=self.args)
            else:
                self.build_engine()

        engine_out = None
        if tensorrt_inference:
            engine_out = inference(self.args, self.input_dict)

        return pytorch_output, onnx_output, engine_out

