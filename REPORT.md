# Task 5: Reflection & Analysis

> ### This file contains description and justification on the pipeline and the analysis.
>
> ### It was prepared as part of GISTDA's Take-Home Examination – Part 4.

### **Author**: Parinda Pannoon (ปะรินดา พานนูน)

## 1. Data challenges:

> What preprocessing decisions did you make and why? Did class imbalance affect your approach?

According to the data exploration, each spectral band has a different intensity range. Therefore, the first preprocessing step was to normalize each band independently to a range of [0, 1]. This provides a consistent input scale for model training while retaining the spectral information from the RGB and NIR bands.

Second, I found that several out-of-bounds patches were identified in the training dataset. These patches contained only zero values (all-black images) and represented NoData areas rather than genuine non-cloud observations. Keeping them would teach a model that a black image means a black mask and reduce pixel accuracy. After removing these invalid samples, the difference between the cloud and non-cloud classes was reduced.

Lastly, I applied data augmentation using horizontal flipping and 90-degree rotations to the images and their corresponding masks. The augmentation further improved the class distribution, resulting in only approximately a 2% difference between cloud and non-cloud pixels, compared with more than 39% in the original dataset.

Class imbalance affected the preprocessing strategy because the original dataset contained substantially more non-cloud than cloud pixels. Without addressing this imbalance in dataset.py before training, the model could become biased toward predicting the majority non-cloud class and may not learn cloud patterns effectively.

Regarding the test dataset, no separate ground-truth masks were provided. Therefore, the available entire_scene ground-truth imagery was divided into smaller 384 × 384 patches, matching the input dimensions used during model training.

## 2. Architecture rationale:

> Why did you choose your model design? What are its limitations?

I used U-Net for binary cloud segmentation because the task requires both semantic understanding of the overall scene and accurate localization at the pixel level. For example, the model needs to recognize the broader spatial patterns of large cloud masses while also identifying precise cloud boundaries and smaller cloud parts.

U-Net consists of an encoder and decoder. The encoder extracts contextual and high-level features, helping the model understand “what” is present in the image. The decoder then reconstructs these features back to the original spatial resolution (384 × 384 pixels), helping determine “where” clouds are located.

I selected U-Net as a fundamental baseline architecture because it provides a good balance between contextual feature extraction and precise localization without using unnecessary architectural complexity. This makes it suitable for initially evaluating whether the information in this dataset is sufficient for cloud segmentation.

<img src="outputs\loss_comparison.png">
Additionally, two loss functions were implemented and compared in this pipeline: Binary Cross-Entropy (BCE) and BCE + Dice loss. BCE evaluates the prediction of each pixel independently and penalizes incorrect classifications between cloud and non-cloud pixels. It was selected as the baseline loss function for the binary segmentation task. BCE + Dice loss was also tested because it directly measures the overlap between the predicted cloud regions and the ground-truth masks. From the experiment, the best-performing model was obtained using BCE loss, achieving the highest validation IoU of 0.815. Therefore, the BCE-based model was selected as the final model for the cloud segmentation task.
<img src="outputs\bce\training_curves.png">
<center>BCE Loss</center>
<img src="outputs\bce_dice\training_curves.png">
<center>BCE_dice Loss</center>

Since this task uses a standard U-Net, 1. one limitation is its reliance on local convolutional operations, which may struggle to capture long-range spatial relationships and global context across very large satellite images. Its performance may also be affected by challenging cases such as thin clouds, bright land surfaces, cloud edges, and cloud shadows. More advanced architectures, such as attention-based models or Vision Transformers, could be explored further to enhance the performance.

U-Net can also require high memory and computational resources, particularly when processing high-resolution satellite imagery. In this task, I used an NVIDIA GeForce GPU to accelerate model training and computation.

- The model was trained for 50 epochs, with the optimizer AdamW, learning rate 0.0001, and patience(early stopping) of 3.

## 3. Results analysis:

> Where does your model succeed and fail? Look at your qualitative predictions — are there patterns in the errors?

The best model achieved 0.87 pixel accuracy, 0.75 cloud IoU, 0.85 F1 / Dice Score, 0.84 precision, and 0.87 recall on the test dataset. The qualitative visualizations show useful segmentation performance (see folder predictions), although the test IoU is 0.065 below the validation IoU (0.815). These statistical scores can be interpreted as follows: the high pixel accuracy of 0.87 indicates that most evaluated pixels were correctly classified. The precision of 0.84 shows that most pixels predicted as clouds were actually clouds, although some false-positive predictions remain. The IoU of 0.75 indicates a substantial overlap between the predicted cloud regions and the ground-truth masks, demonstrating good overall cloud segmentation performance. However, differences remain, particularly around complex cloud boundaries, small or thin clouds, and challenging surface conditions.

I selected 10 representative samples from various scenes, including fully cloud-covered, cloud-free, and partially cloudy conditions. The selected samples also represent different land-cover characteristics, including agricultural areas, land with rivers, mountainous areas, and a bright snow/ice-covered scene. Overall, the results show that the trained U-Net can successfully identify the main cloud regions across different land-cover conditions and levels of cloud coverage.
For clear or almost cloud-free scenes, such as patch_100, the model performs very well and correctly predicts almost all pixels as non-cloud. This indicates that the model can recognize dark and land surfaces without incorrectly classifying them as clouds.

<img src="outputs\predictions\prediction_patch_342_17_by_6_LC08_L1TP_050024_20160520_20170324_01_T1.png">
For scenes containing scattered clouds, such as patch_112, patch_126, and patch_342, the model successfully identifies the main individual cloud objects and their approximate locations. However, some small cloud fragments and detailed cloud boundaries are missed, suggesting that the model performs better at detecting the main cloud bodies, while its ability to capture fine-scale cloud structures could still be improved.

<img src="outputs\predictions\prediction_patch_90_5_by_6_LC08_L1TP_034033_20160520_20170223_01_T1.png">

For the heavily cloud-covered scene (patch_122, patch_90), the prediction is also very close to the ground truth, with most of the image correctly classified as cloud. This demonstrates that the model can effectively handle scenes with both low and high levels of cloud coverage.

<img src="outputs\predictions\prediction_patch_249_11_by_19_LC08_L1TP_064012_20160420_20170223_01_T1.png">
A notable failure case is observed in patch_249, where the scene contains highly reflective snow/ice surfaces, while the ground truth indicates no cloud coverage. The model incorrectly classifies several bright areas as clouds, indicating that it still has difficulty distinguishing clouds from bright snow/ice surfaces. Therefore, highly reflective surface conditions remain challenging for the model and can lead to false-positive predictions.

Further development is required to improve the model's ability to distinguish bright snow reflectance and clouds, as well as preserve the precise spatial extent of clouds, including capturing fine-grained cloud pixels more accurately.

## 4. Improvements

> If given more time, what would you change? (e.g., data augmentation strategies, architecture changes, multi-scale inputs)

While the prediction results demonstrate good overall performance and provide useful insights, there is still room for improvement. First, I would collect more diverse training samples, particularly challenging scenes containing snow/ice, highly reflective surfaces, thin clouds, cloud shadows, and different land-cover types. Additional augmentation techniques, such as brightness and contrast adjustments, could also increase the variability of the training data and help the model better distinguish clouds from visually similar surface features.

Since some of the training images also appear blurry or have limited spatial detail, I would explore deep-learning-based super-resolution techniques to enhance image clarity. For example, Sentinel-2 Deep Resolution 3.0 is a deep-learning super-resolution approach designed to upscale multispectral Sentinel-2 imagery while preserving subtle spectral variations. Such an approach could potentially improve the visibility of fine-scale features and support more precise cloud-boundary segmentation.
According to Jain et al. (2021), GANs can be used to generate synthetic data for training-set augmentation, potentially improving the prediction accuracy of image segmentation models.

Regarding the model architecture, increasing the number of feature channels in the deeper layers of the U-Net could increase the model's capacity to learn more complex features and patterns, such as different cloud shapes and fragmented cloud structures. Additionally, further hyperparameter tuning, particularly the learning rate, could help improve training stability and enable the model to be more stable and effective for better segmentation performance.

For the EDA, I would also further explore the test dataset, since only the training dataset was analyzed in this experiment. This could also help determine whether the test dataset represents similar or more challenging conditions compared with the training dataset.
