In this project, we trained both a DCGAN and a Wasserstein DCGAN to generate new samples based on a dataset of clips of British people talking.

The repo is organized as follows:

- wgan.py and gan.py are the scripts to train the models
- critic.pt, discriminator.pt, wgan_generator.pt, and gan_generator.pt are the saved model weights
- generate_british_sounds.py generates samples with the wgan
- process_british_sounds.py generates examples of real data when processes like generated samples
- evaluate_britishness.py computes an average realness score over a dataset using the critic
- evaluate_britishness_demo.py computes a realness score for demo audios using the critic
- generated_samples contains wgan outputs
- real_samples contains processed real data
- demo_samples contains samples to be used to compute realness
- demo_specs contains the spectrograms outputted by the demos
- gan_samples contains generated dcgan outputs

Slides describing the project can be found here:
https://docs.google.com/presentation/d/1eoeWXx3gvZWDktkzBOAYwlzUyv_X8_cF_bt0hSr0QIM/edit?usp=sharing
