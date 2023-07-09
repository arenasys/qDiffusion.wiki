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
masked = vae(image * (1.0 - masks))
THEN
input = cat([latent, mask, masked])
```

*Inpainting ControlNets* work differently, they take a 3 channel input (so not encoded) of the masked image with the masked areas set to -1 and the image areas being from 0 to 1, also using a binary mask. So if you imagine the black masked areas actually being -1, the control net input looks like:

![control](https://github.com/arenasys/qDiffusion/assets/79061310/2a74143c-c37d-4cc4-97e2-ffe3ecbb87dd)

ControlNets have a single input for the entire batch, so a Batch size of 1 should be used if you want to Inpaint with Controlnets.

*Inpainting models* and *Inpainting ControlNets* also employ the regular inpainting method to ensure they blend properly without seams and without subtly changing areas outside the mask (Due to VAE encoding/decoding, low strength, etc)


