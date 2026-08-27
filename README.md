# comfyui_toriigate_fix

ComfyUI custom nodes for [Minthy/ToriiGate-0.5](https://huggingface.co/Minthy/ToriiGate-0.5), an image captioning model for anime-style and digital art.

Original Model: [Minthy/ToriiGate-0.5](https://huggingface.co/Minthy/ToriiGate-0.5)
GGUF Models: [DraconicDragon/ToriiGate-0.5-GGUF](https://huggingface.co/DraconicDragon/ToriiGate-0.5-GGUF)

---

## Bug Fix Version

This is a maintained fork of the original repository.  
The original plugin seems no longer updated, so this branch focuses on bug fixes for existing nodes.

> [!Note]
> No new features have been added. Only existing abnormal behaviors and compatibility issues are fixed.

## ChangeLog

- Fixed undefined `toriigate_model` error
- Fixed uninitialized `torch` variable issue
- Fixed "ToriiGate Grounding Builder" widget visibility and non-shrinking node height issues under ComfyUI Nodes 2.0
