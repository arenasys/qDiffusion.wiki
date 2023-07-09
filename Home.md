## Prompting
See the [Prompting](https://github.com/arenasys/qDiffusion/wiki/Getting-started#prompts) section in the *Getting started* for the basic features. This section will focus on technical details.

### Parsing
The prompt needs to be parsed to build a schedule, figure out weights and which networks are active.
First step is to build a parse tree of the prompt, this is done with [lark](https://github.com/lark-parser/lark), all the code and grammar is [here](https://github.com/arenasys/sd-inference-server/blob/master/prompts.py). Then for every step we walk the parse tree, choosing the appropriate path for the step, keeping track of weights and networks. Steps where nothing changes are removed. For example:
```
the [cat:dog:5] sat on the [mat:log:5]
[(5, [['the cat sat on the mat', 1.0]]), (10, [['the dog sat on the log', 1.0]])]

the (cat) sat on the [log]
[(10, [['the ', 1.0], ['cat', 1.1], [' sat on the ', 1.0], ['log', 0.9]])]

the cat sat on [the mat:mars <lora:fernando-correa>:5]
[(5, [['the cat sat on the mat', 1.0]]), (10, [['the cat sat on mars ', 1.0], ('lora:fernando-correa', 1.0, 1.0, False)])]
```

### Tokenizing
Next the prompts need to be tokenized. CLIP doesnt process raw text, it only understands the numeric tokens that are part of its vocabulary. Each token corresponds to some text. Lots of words have their own token, but there are also tokens to represent parts of words, punctuation, emojis, etc. For example `hello world` is interpreted as `hello world</w>` and becomes `3306 1002`. Where as `arenasys` is interpreted as `aren as ys</w>` and becomes `4033 587 961`. The `</w>` means any word delimiter, which generally matches any number of space/whitespace characters. So `hello    world` is still encoded to `3306 1002`. The full vocabulary can be seen [here](https://github.com/arenasys/sd-inference-server/blob/master/tokenizer/vocab.json).

```
the (cat) sat on the [log]
[['the ', 1.0], ['cat', 1.1], [' sat on the ', 1.0], ['log', 0.9]]
[[(518, 1.0), (2368, 1.1), (3279, 1.0), (525, 1.0), (518, 1.0), (7383, 0.9)]]
```

### Encoding
CLIP encodes 77 tokens at a time. Two of the tokens are start and end tokens, and any remaining spots are filled with the padding token. Leaving 75 available tokens to fill which is called a chunk. Tokens inside a chunk affect each other, meaning descriptions tend to blend together. The `BREAK` keyword can be used to end the current chunk early and start a new one. Also the `START` and `END` keywords can be used to insert start and end tokens anywhere. 

Since commas are often used to delimit prompts it will try split the prompt into chunks on commas instead of breaking apart words or sentences.

CLIP consists of two main parts, the Embeddings and the Encoder. The Embeddings are a mapping from every token to a distinct vector, and the Encoder is model containing a number of layers which process these vector embeddings. CLIP first maps every token into a vector via its Embeddings, then those are sent through the Encoder and the resulting data is used to guide the UNET. 

There are also the Embeddings you can download and use, these bypass CLIP's built-in Embeddings as they contain their own vectors to use instead. 

`CLIP Skip` is also implemented here, it specifies how many of the Encoder's final layers to skip. Its been observed that the final layers of the Encoder tends to simplify down the data meaning it performs worse for guidance. Most modern models are trained with the final layer skipped, so a `CLIP Skip` of 1.

For SDv1 the vectors have a dimension of 768, for SDv2 its 1024. So the tensor shape as its encoded looks like:
```
"hello world" -> Tokenizing -> [77] -> Embedding -> [77, 768] -> Encoding -> [77,768]
```
Since each input token still corresponds to an output vector we can apply weighting to them by just multiplying the vector by the tokens weight. The chunk is then normalized back after, meaning ultimately the weightings are relative.

After every chunk has been encoded they are all concatenated together to form the final conditioning used by the UNET. Because of scheduling the UNET could be using completely different conditioning every step.

## Inpainting
Used to selectively denoise part of an image, access by adding a `Mask` and linking it to an image you want to edit. With no mask specified the entire image will be affected.

![Screenshot from 2023-07-09 15-44-54](https://github.com/arenasys/qDiffusion/assets/79061310/84bcaa01-7d8d-4e74-a4e1-2ef15f65c369)

### Controls
Inpainting has a few parameters for controlling how the masks and images are processed.

![params](https://github.com/arenasys/qDiffusion/assets/79061310/c3a5b958-7b1e-43ae-92e6-b67edbefccc3)

`Strength` controls how much noise is added before denoising. At 0.0 no noise is added, nothing is denoised, so image remains the same. At 1.0 the full amount of noise is added, so the image can change completely. This also affects how many steps need to be done, lower strength means less steps.

The mask is processed with the `Mask Blur` and `Mask Expand` parameters before being used. `Mask Blur` applies a blur to the mask which helps avoid seams. `Mask Expand` will expand the mask outwards in all directions. 

`Padding` affects the area of the image thats actually used, called the extent. The extent is shown on the mask with a red/green box. Red means you will be denoising at a lower resolution than the source image, making the end result blurry. The extent area is upscaled to your specified resolution before denoising.

`Upscaler` is the method for upscaling the image. There are few reason to change this from Lanczos.

`Mask Fill` controls how the masked area is prepared before denoising. `Original` keeps the image as it is, `Noise` completely replaces the masked area with noise. `Noise` mode requires a `Strength` of 1.0 to work optimally.

### Technical
Masking requires the whole input set to be cropped to the extent then upscaled to the target resolution. Enable `Artifacts` to see the inputs after processing.

Once denoised, the masked area of the output is extracted and overlayed back on the original input image.

![show2](https://github.com/arenasys/qDiffusion/assets/79061310/cd614831-c720-4a00-9af9-dad0c1ab324a)

Normal inpainting is done by simply freezing areas outside the mask so they dont change during denoising. This is done each step after the prediction is made, note the mask is inverted.
`prediction = (original * mask) + (prediction * (1 - mask))`

*Inpainting models* have 9 input channels for their UNET compared to the normal 4 since they also take the masked image latent and the mask as input. The masking happens before VAE encoding but after the image has been scaled to between -1.0 to 1.0, so the masked area appears gray. The mask is also rounded to be binary.

![show](https://github.com/arenasys/qDiffusion/assets/79061310/12f52a33-f630-4729-8924-206ede0dfc1b)

```
mask = round(mask)
masked = vae(image * (1.0 - mask))
THEN
input = cat([latent, mask, masked])
```

*Inpainting ControlNets* work differently, they take a 3 channel input (so not encoded) of the masked image with the masked areas set to -1 and the image areas being from 0 to 1, also using a binary mask. So if you imagine the black masked areas actually being -1, the control net input looks like:

![control](https://github.com/arenasys/qDiffusion/assets/79061310/2a74143c-c37d-4cc4-97e2-ffe3ecbb87dd)

ControlNets have a single input for the entire batch, so a Batch size of 1 should be used if you want to Inpaint with Controlnets.

*Inpainting models* and *Inpainting ControlNets* also employ the regular inpainting method to ensure they blend properly without seams and without subtly changing areas outside the mask (Due to VAE encoding/decoding, low strength, etc)


