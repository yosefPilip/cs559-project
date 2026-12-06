# U-Net experiments (Seth Blanchard)

Copied from Seth's notes. Logs: `results/logs/`; figures: `results/figures/`. The final checkpoint `final_2000.pt` (194 MB) is shared on Google Drive, not committed.

Started with baseline mode trained on default parameters model is saved as `baseline`.

# Testing Rounds

## Round 1
Tested learning rate sweeping from $1 \times 10^{-2}$ to $1 \times 10^{-5}$. Best parameter was found to be the default of $1 \times 10^{-3}$ which was used for all later runs.

## Round 2
Tested width with an initial spread from 16 to 96 in steps of 16. Something odd was noticed at 32 and more testing was done around there that revealed instability from around 25 to 45. Best width was found to be 80 and is the width used in all later runs.

## Round 3
Tested depth from 1 to 5 with plans to go to 6 but was limited by hardware as model required more than 16 GB of VRAM. Ran tests again from 1 to 6 using width of 32 due to the instability of the graph. Both runs concurred that a depth of 4 was best for the model and this was used for all later runs.

## Round 4
Tested batch size initially used 8, 16, 24 but noticed decreasing curve and added 4, 2, 5, and 6. Found the best to be a batch size of 5, this also had an increased distance between training and validation loss which suggests this helps generalization of the model. This value was used for all future runs.

## Round 5
Ran ablation testing where each of the following was tested individually, switching to L2 loss, no augmentation, no residual, and no skip. Removing skip connections had terrible results, while changing the other values had small but noticeable effects on the outcome. The change to L2 loss was evaluated using the PSNR value and had a value lower than the baseline by 0.036. Overall the changes tested with the ablation runs were found to either have almost no impact or a negative impact thus it is best to stick with the default.

Additional note, I also ran these tests using two different seeds and took the average due to how close some of the values were and it had little effect.

## Round 6
Tested training limit with values that represented 25%, 50%, 75%, and 100% of the data used in training the baseline. Results were a nearly straight line with decreasing loss for increasing training data. Shows that if we were to continue to increase the size of the dataset used for training we should expect to see better results.

## Final Run
Running model for 2,000 epochs using the best hyperparameters found. Model trains using 4.3 GB of VRAM.