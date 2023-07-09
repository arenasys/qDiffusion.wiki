## Prompting
### Parsing
The prompt needs to be parsed to build a schedule and figure out weights, networks, etc.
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
Masking requires the whole input set to be cropped to the extent then upscaled to the target resolution. Enable `Artifacts` to see the inputs after processing.

Once denoised, the masked area of the output is extracted and overlayed back on the original input image.

![show2](https://github.com/arenasys/qDiffusion/assets/79061310/cd614831-c720-4a00-9af9-dad0c1ab324a)

Normal inpainting is done by simply freezing areas outside the mask so they dont change during denoising. This is done each step after the prediction is made, note the mask is inverted.
```
prediction = (original * mask) + (prediction * (1 - mask))
```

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

## Operation
### Startup
qDiffusion is capable of installing from scratch, even without python installed. This is an automatic process:
1. `qDiffusion.exe`. Ensures python is available, downloading if needed. Then runs `launch.py`
2. `launch.py`. Ensures a venv is active and PyQT5 is installed. Then imports `main.py`
	- Qt cannot be loaded from paths containing unicode characters (`ユニコード`, etc)
	- The venv is installed at the base of the drive if this is detected (`C:\qDiffusion`)
3. `main.py`. Bootstraps the GUI:
	1. Starts the GUI in a minimal state. The splash screen is shown while QML sources are compiled.
	2. Ensures the requirements are met for the chosen mode (`Nvidia`, `AMD`, or `Remote`).
		- Install screen prompts the user to install missing requirements (`requirements_*.txt`)
		- Skipped if no venv is active. Forced to show if `config.json` contains `'show': true`
		- Versions are not enforced, so different versions of torch/diffusers/xformers can be used.
	3. Starts the full GUI `Main.qml`, `gui.py`. Tabs are initialized, loaded and connected to the GUI.

Run `python source\main.py` directly to prevent qDiffusion from messing with venv's or the environment.

### Updating
Updating with the GUI is equivilent to `git fetch; git reset -hard HEAD`, so **ALL CHANGES MADE TO THE CODE WILL BE LOST**. Manually updating can be done by `git pull; cd source/sd-inference-server; git pull`.

### Backend
The backend is started once the GUI is ready, and can be reloaded via `File->Reload`.

In local inference mode (`Nvidia or AMD`) the inference repo is cloned into `source\sd-inference-server`, then a child process called `LocalInference` is created to run the server (`local.py`). Communication happens directly between the GUI and inference processes, so the server is not exposed on any network interface. A separate process is required since python will freeze for multiple seconds when importing large libraries (`torch`, `diffusers`, etc).

In remote mode (`remote.py`) the inference repo is not cloned and there is no child process, instead a thread will run a websocket client and relay requests/responses to the remote websocket server (`server.py`), all messages are BSON encoded and encrypted for authentication (before TLS). Any websocket aware HTTP proxy can route these connections. The server is mostly stateless, each request is fully independent, and all responses are relayed back to the client without writing to the disk (except for some error logging). The exception is the models, which are managed between requests to reduce overhead and VRAM usage.