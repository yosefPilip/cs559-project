# Presentation script

6 minutes + 2 minutes Q&A. Slides: `slides.pdf` in this folder.
Each note says who speaks and for how long.

## 1. Un-blurring galaxies

Yosef, about 10 seconds. We are Team Astronomical Deconvolution. Our project: take a galaxy image that has been blurred and made noisy, and get the sharp image back. Strip, left to right: the sharp galaxy, the blur kernel (the PSF), the blurred image, and the blurred-plus-noisy image that a telescope would actually record.

## 2. Recover the sharp galaxy from a blurred, noisy observation

Yosef, 45 seconds. Every ground-based telescope image is a blurred, noisy version of the sky. The blur is the point spread function, the noise comes from counting photons and from the camera. Our input is a degraded image, our output the sharp one: a supervised low-level vision task. The catch: to undo blur you amplify fine detail, and fine detail is where the noise is. We ask three questions: which method is most accurate, how robust is each one, and why does each fail.

## 3. 1,000 real galaxies, degraded with a known PSF

Justin, 45 seconds. We use 1,000 colour galaxy images from Galaxy10 DECaLS, cropped to 128 by 128. We blur each with a Gaussian PSF of random width and add photon and read noise, and we save the exact PSF of every image. Split 700, 150, 150 by galaxy, so no galaxy is in both training and test. Validation is only for tuning; test is used once. Two stress tests: the same test galaxies with much stronger blur and noise, and a Moffat PSF, which has wider wings like real telescopes and which the U-Net never saw. The strip shows one galaxy in each test set.

## 4. Two classical baselines and one learned model

Yosef on the classical half, Seth on the U-Net, 90 seconds together. Wiener: blur is a multiplication in Fourier space, so you divide it out, but where the blur wiped a frequency to almost zero you’d be dividing noise by zero, so Wiener adds a damping constant K. Richardson–Lucy: an iterative loop, blur your guess, compare with the observed image, correct, repeat; its knob is how many times. Both written from scratch, both tuned on validation, both given the true PSF. Seth: the U-Net is an encoder–decoder; skip connections pass fine detail across, and it predicts a correction to the input rather than a whole new image. We tuned learning rate, width, depth and batch size; final model is width 80, depth 4, trained 2,000 epochs. It never sees the PSF.

## 5. Noise, not blur, is what ruins these images

Yosef, part of results, about 40 seconds. Because we made the damage ourselves, we can split it. Blue: how good the input would be if we removed only the noise. Orange: if we removed only the blur. At every level, removing noise helps more, so this is a noise-limited problem. That explains all the classical results: Wiener barely beats doing nothing, RL gets worse with every iteration because each step sharpens noise, and Wiener actually scores higher with the wrong, wider PSF because that makes it a stronger smoother. That is the gap a learned model can fill.

## 6. The U-Net beats Wiener by 3.4 dB, without the PSF

Seth, 50 seconds. On the standard test set the U-Net reaches 27.35 dB and 0.60 SSIM: 3.4 dB above Wiener, and better on every one of the 150 test galaxies, even though Wiener knows the exact PSF and the U-Net doesn’t. It also holds up on the Moffat PSF it never saw, plus 1.4 dB. Only at the severe level does Wiener edge ahead. Ablation: removing skip connections destroys it, it scores the same as doing nothing; residual output, augmentation and L1 loss each help a little. Tuning: learning rate mattered most; size barely mattered. Training ran 2,000 epochs but validation was best at epoch 274, after that it overfits, so we keep that checkpoint.

## 7. Restores structure, fails off-distribution

Justin, 60 seconds. Left: typical test galaxies. The U-Net brings back the spiral arms and separates the merging pair; Wiener just smooths and RL keeps the noise. Top right, our best case: a bright galaxy buried in photon noise; the U-Net finds a second core you can’t see in the input. Bottom right, a failure: on the severe set the noise is several times what the network trained on, so it leaves grain in the background and misses faint sources, and Wiener, whose smoothing doesn’t depend on training data, wins on 95 of the 150 severe images. Our hypothesis: a learned model only knows the noise levels it was shown.

## 8. Next: give the network the physics

Yosef, 30 seconds. Limitations: our sharp targets are themselves ground-based images with their own noise, our PSFs are synthetic and the same across the image, and 700 training images is small, which is why the network overfits. Next steps: give the network the physics, either the PSF as an input or a Wiener step built into it, train on many PSFs and noise levels so the severe failure goes away, and use space-telescope images as cleaner targets, checking flux and shape so it never invents sources. Thank you, we’re happy to take questions.
