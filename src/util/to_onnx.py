from collections import OrderedDict
import torch
import torch.onnx
import torchvision.models as models

# 如果.pth.tar文件保存时节点名加了前缀或后缀，则通过遍历删除。此处以遍历删除前缀"module."为例。若无前缀后缀则不影响。
def proc_nodes_module(checkpoint, AttrName):
    new_state_dict = OrderedDict()
    for key, value in checkpoint[AttrName].items():
        if key == "module.features.0.0.weight":
            print(value)
        # 根据实际前缀后缀情况修改
        if(key[0:7] == "module."):
            name = key[7:]
        else:
            name = key[0:]

        new_state_dict[name] = value
    return new_state_dict

def convert(model_path):
    checkpoint = torch.load("./checkpoint.pth.tar", map_location=torch.device('cpu'))    # 根据实际文件名称修改
    checkpoint['state_dict'] = proc_nodes_module(checkpoint,'state_dict')
    model = models.resnet50(pretrained = False)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    input_names = ["actual_input_1"]
    output_names = ["output1"]
    dummy_input = torch.randn(1, 3, 224, 224)
    torch.onnx.export(model, dummy_input, "resnet50.onnx", input_names = input_names, output_names = output_names, opset_version=11)    # 输出文件名根据实际情况修改

if __name__ == "__main__":
    baseline = "basline9"  #
    model_idx = 19
    model_path = "/data/rd-1-alg/cm-audio/experiment_new/exp/" + baseline + "/model" + str(model_idx) + ".tar"
    convert(model_path=model_path)