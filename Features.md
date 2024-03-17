## Generate tab
This is the important tab. It has four sections, the Input and Output areas, the Prompts, and the Options bar. There's also the Generate button and Status label. Right click the Generate button for a Generate Forever option, click while generating to abort. Many things can be dragged around, most importantly images can be dragged into an Input to set the image, or into the Prompt area to import from the images metadata. Input and Output tiles have a right click menu.

![generate_sections](https://github.com/arenasys/qDiffusion/assets/79061310/0c43efaa-3fb5-494d-91cd-4fef1e4ff5dd)

### Modes
The mode of operation depends on the Inputs and some Parameters. The current mode is shown in the Options bar.
| Mode | Requirement | Details |
| - | - | - |
| Txt2Img | No image input. | - |
| Txt2Img + HR | No image input and `HR Factor` greater than `1.0`. | See Highres. |
| Img2Img | Image input. | See Img2Img. |
| Inpainting | Image input and linked Mask input. | See Inpainting. |
| Upscaling | Image input and `Steps` set to `0`. | See Upscaling. |
| Segmenting | Segment input. | See Segmentation. |

### Inputs
There many types of Inputs, all added by pressing the `+` button in the Input area. Multiple inputs can be used simultaneously, they are shown to be linked together if they are compatible. Inputs link from right to left (so put Image on the far left). Some input types have special behavior and features, see their section for details.
| Input | Linking | Details |
| - | - | - |
| Image | None. | See Img2Img. |
| Mask | Links to an Image. | See Inpainting. |
| Subprompts | Links to an Image, or used standalone. | See Subprompts. |
| Control | Links to an Image, or used standalone. | See Controlnets. |
| Segment | Used standalone. | See Segmentation. |


### Outputs
These show in the Output area. Double click to open in the viewer, arrow keys control the viewer. `Preview` and `Artifacts` only affect output tiles, see Parameters.