import os
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import numpy as np


def load_engine(engine_path):
    with open(engine_path, 'rb') as f:
        engine_data = f.read()

    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(engine_data)
    return engine


def create_context(engine):
    context = engine.create_execution_context()
    return context


class HostDeviceMem(object):
    def __init__(self, host_mem, device_mem):
        self.host = host_mem
        self.device = device_mem

    def __str__(self):
        return "Host:\n" + str(self.host) + "\nDevice:\n" + str(self.device)

    def __repr__(self):
        return self.__str__()


def allocate_buffers(engine):
    inputs = []
    outputs = []
    bindings = []
    stream = cuda.Stream()

    for binding in range(engine.num_bindings):

        size = trt.volume(engine.get_binding_shape(binding))
        dtype = trt.nptype(engine.get_binding_dtype(binding))

        if size < 0:
            break

        host_mem = cuda.pagelocked_empty(size, dtype)
        device_mem = cuda.mem_alloc(host_mem.nbytes)
        bindings.append(int(device_mem))
        if engine.binding_is_input(binding):
            inputs.append(HostDeviceMem(host_mem, device_mem))
        else:
            outputs.append(HostDeviceMem(host_mem, device_mem))
    return inputs, outputs, bindings, stream


def do_inference_v2(context, bindings, inputs, outputs, stream):
    # Transfer input data to the GPU.
    [cuda.memcpy_htod_async(inp.device, inp.host, stream) for inp in inputs]
    # Run inference.
    context.execute_async_v2(bindings=bindings, stream_handle=stream.handle)
    # Transfer predictions back from the GPU.
    [cuda.memcpy_dtoh_async(out.host, out.device, stream) for out in outputs]
    # Synchronize the stream
    stream.synchronize()
    # Return only the host outputs.
    return [out.host for out in outputs]


# def inference(args, inputs_dict):
#     engine = load_engine(os.path.join(args.save_path, args.engine_name))
#     context = create_context(engine)

#     context.active_optimization_profile = 0
#     context.set_binding_shape(0, (1, 48))
#     context.set_binding_shape(1, (1, 48))
#     context.set_binding_shape(2, (1, 48))

#     inputs, outputs, bindings, stream = allocate_buffers(engine)

#     input_ids, attention_mask, token_type_ids = (v for k, v in inputs_dict.items())
#     print(f"input_ids: {input_ids}")
#     print(f"attention_mask: {attention_mask}")
#     print(f"token_type_ids: {token_type_ids}")

#     inputs[0].host = input_ids.cpu().numpy().astype(np.int32)
#     inputs[1].host = token_type_ids.cpu().numpy().astype(np.int32)
#     inputs[2].host = attention_mask.cpu().numpy().astype(np.int32)

#     out = do_inference_v2(context, bindings, inputs, outputs, stream)
#     return out
def inference(args, inputs_dict):
    engine = load_engine(os.path.join(args.save_path, args.engine_name))
    context = create_context(engine)

    context.active_optimization_profile = 0

    seq_len = list(inputs_dict.values())[0].shape[1]
    context.set_binding_shape(0, (1, seq_len))  # input_ids
    context.set_binding_shape(1, (1, seq_len))  # attention_mask

    inputs, outputs, bindings, stream = allocate_buffers(engine)

    input_ids, attention_mask = (v for k, v in inputs_dict.items())
    print(f"input_ids: {input_ids}")
    print(f"attention_mask: {attention_mask}")

    inputs[0].host = input_ids.cpu().numpy().astype(np.int32)
    inputs[1].host = attention_mask.cpu().numpy().astype(np.int32)

    out = do_inference_v2(context, bindings, inputs, outputs, stream)
    return out


