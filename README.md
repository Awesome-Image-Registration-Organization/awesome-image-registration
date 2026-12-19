# Awesome Image Registration

A curated list of image registration related books, papers, videos, and toolboxes 

[![Stars](https://img.shields.io/github/stars/youngfish42/image-registration-resources.svg?color=orange)](https://github.com/youngfish42/image-registration-resources/stargazers)  [![知乎](https://img.shields.io/badge/%E7%9F%A5%E4%B9%8E-%E5%9B%BE%E5%83%8F%E9%85%8D%E5%87%86%E6%8C%87%E5%8C%97-blue)](https://zhuanlan.zhihu.com/Image-Registration)  [![Awesome](https://awesome.re/badge-flat.svg)](https://awesome.re) [![License](https://img.shields.io/github/license/youngfish42/image-registration-resources.svg?color=green)](https://github.com/youngfish42/image-registration-resources/blob/master/LICENSE) 

[**Image registration**](https://en.wikipedia.org/wiki/Image_registration) is the process of transforming different sets of data into one coordinate system. Data may be multiple photographs, and from different sensors, times, depths, or viewpoints.

It is used in computer vision, medical imaging, military automatic target recognition, compiling and analyzing images and data from satellites. Registration is necessary in order to be able to compare or integrate the data obtained from different measurements. 

We use another project to automatically track updates to IR papers, click on [IR-paper-update-tracker](https://github.com/Awesome-Image-Registration-Organization/IR-paper-update-tracker) if you need it.

Please note that if this page does not display the full content, please visit the [official homepage](https://awesome-image-registration-organization.github.io/awesome-image-registration/) for full information.

## **How to contact us**

We have QQ Group  【配准萌新交流群】（**已满3000人**）869211738  欢迎加入【配准萌新交流（二群)】 929134506 and Wechat Group 【配准交流群】（**已满员**） for comunications.


**More items will be added to the repository**.
Please feel free to suggest other key resources by opening an issue report,
submitting a pull request, or dropping me an email @ (im.young@foxmail.com).
Enjoy reading!


[**Paper Lists**](#Paper-Lists)

- 2020s: [2027](#2027) [2026](#2026) [2025](#2025) [2024](#2024) [2023](#2023) [2022](#2022) [2021](#2021) [2020](#2020)
- 2010s: [2019](#2019) [2018](#2018) [2017](#2017) [2016](#2016) [2015](#2015) [2014](#2014) [2013](#2013) [2012](#2012) [2011](#2011) [2010](#2010)
- 2000s: [2009](#2009) [2008](#2008) [2007](#2007) [2006](#2006) [2005](#2005) [2004](#2004) [2003](#2003) [2002](#2002) [2001](#2001) [2000](#2000)
- 1990s: [1999](#1999) [1998](#1998) [1997](#1997) [1996](#1996) [1995](#1995) [1994](#1994) [1993](#1993) [1992](#1992) [1991](#1991) [1990](#1990)
- 1980s & earlier: [1989](#1989) [1988](#1988) [1987](#1987) [1986](#1986) [1985](#1985) [1984](#1984) [1983](#1983) [1982](#1982) [1981](#1981) [1980](#1980) [1979](#1979) [1977](#1977) [1975](#1975) [1972](#1972)

**[Learning Resources](#Learning-Resources)**

- [Datasets](#Datasets)
- [Competitions](#Competitions)
- [Toolbox](#Toolbox)
- [Books](#Books)
- [Tutorials](#Tutorials)
- [Blogs](#Blogs)
- [Courses Seminars and Videos](#Courses-Seminars-and-Videos)
- [Conferences and Workshops](#Conferences-and-Workshops)
- [Journals](#Journals)



---

# Paper Lists

A paper list of image registration. 

###  Keywords 

 **`medi.`**: medical image |  **`nat.`**: natural image |  **`rs.`**: remote sensing   |  **`pc.`**: point cloud

 **`data.`**: dataset  |   **`dep.`**: deep learning

 **`oth.`**: other, including  correspondence, mapping, matching, alignment...

Statistics: :fire:  code is available & stars >= 100  |  :star: citation >= 50



### Update log

*Last updated: 2026/12/19*

*2026/12/19* - merge 476 new papers from [IR-Papers.md](https://github.com/Awesome-Image-Registration-Organization/IR-paper-update-tracker/blob/main/IR-Papers.md), including the new 2027 list and supplements for 2023-2026.

*2026/10/17* - merge 179 new papers from [IR-Papers.md](https://github.com/Awesome-Image-Registration-Organization/IR-paper-update-tracker/blob/main/IR-Papers.md), including 2026 updates, NeurIPS 2025, and historical supplements.

*2026/05/21* - major update: merge ~3,500 papers from [IR-Papers.md](https://github.com/Awesome-Image-Registration-Organization/IR-paper-update-tracker), extend coverage from 2026 to 1972 (51 years), add new venues (TMI, JBHI, IPMI, MM, IJCV, etc.), unify paper format, and remove duplicates.

*2025/09/21* - update recent papers

*2025/04/25* - update recent papers and add the repository link of [Awesome-Medical-Image-Registration](https://github.com/Alison-brie/Awesome-Medical-Image-Registration)

*2024/12/03* - update recent papers

*2024/04/30* - update recent papers on [TPAMI](https://dblp.org/search?q=registra%20type%3AJournal_Articles%3A%20venue%3AIEEE_Trans._Pattern_Anal._Mach._Intell.%3A)/[MICCAI](https://dblp.org/search?q=registra%20venue%3AMICCAI%3A)/[CVPR](https://dblp.org/search?q=registra%20%20venue%3ACVPR%3A)/[ICCV](https://dblp.org/search?q=registra%20venue%3AICCV%3A)/[ECCV](https://dblp.org/search?q=registra%20venue%3AECCV%3A)/[AAAI](https://dblp.org/search?q=registra%20type%3AConference_and_Workshop_Papers%3A%20venue%3AAAAI%3A)/[NeurIPS](https://dblp.org/search?q=registra%20venue%3ANeurIPS%3A)/[MIA](https://dblp.org/search?q=registra%20type%3AJournal_Articles%3A%20venue%3AMedical_Image_Anal.%3A)/[ICLR](https://dblp.org/search?q=registra%20type%3AConference_and_Workshop_Papers%3A%20venue%3AICLR%3A)

*2023/03/02* - add papers according to [3D-PointCloud](https://github.com/zhulf0804/3D-PointCloud), update recent papers on CVPR/ECCV 2022

*2022/07/27* - update recent papers on ECCV 2022

*2022/07/14* - add the corresponding open source code for the 2022 papers

*2022/07/12* - update recent papers on AAAI 2022 and add information about competitions

*2022/06/19* - update recent TPAMI papers (2017-2021) about image registration according to dblp search engine, update recent MICCAI papers  about image registration according to  [MICCAI-OpenSourcePapers](https://github.com/JunMa11/MICCAI-OpenSourcePapers).

*2022/06/18* - update recent papers (2017-2021) on CVPR/ICCV/ECCV/AAAI/NeurIPS/MIA about image registration according to dblp search engine.

*2022/06/18* - update papers (2020-2022) about point cloud registration from [awesome-point-cloud-analysis-2023](https://github.com/NUAAXQ/awesome-point-cloud-analysis-2023).

*2020/04/20* - update recent papers (2017-2020) about point cloud registration and make some diagram about history of image registration.

## 2027

### MIA
- Distribution matching based personalized federated learning for multi-center, cross-modal liver image registration. [[PUB](https://doi.org/10.1016/j.media.2026.104365)] [[CODE](https://github.com/ZIC-skyzrc/PDDM-SynReg)] [**`medi.`**] [**`dep.`**]
- Learning efficient non-rigid registration in k-space for accelerated Magnetic Resonance Imaging. [[PUB](https://doi.org/10.1016/j.media.2026.104296)] [**`medi.`**]
- RadGS-Reg+: Teacher-student radiative Gaussian reconstruction and 3D/3D registration for lumbar CT/X-ray registration. [[PUB](https://doi.org/10.1016/j.media.2026.104319)] [**`medi.`**] [**`pc.`**] [**`data.`**] [**`dep.`**]
- Unsupervised high-resolution 3D MRI motion correction via physics-informed implicit neural representations. [[PUB](https://doi.org/10.1016/j.media.2026.104335)] [[CODE](https://github.com/AMRI-Lab/MoCo-3DRadial)] [**`medi.`**]

## 2026

### CVPR
- ARES: Unifying Asymmetric RGB-Event Stereo for Probabilistic Scene Flow Estimation. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Lee_ARES_Unifying_Asymmetric_RGB-Event_Stereo_for_Probabilistic_Scene_Flow_Estimation_CVPR_2026_paper.html)] [**`dep.`**] [**`oth.`**]
- A Stitch in Time: Learning Procedural Workflow via Self-Supervised Plackett-Luce Ranking. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Che_A_Stitch_in_Time_Learning_Procedural_Workflow_via_Self-Supervised_Plackett-Luce_CVPR_2026_paper.html)] [[CODE](https://github.com/visurg-ai/PL-Stitch)] [**`medi.`**] [**`dep.`**] [**`oth.`**]
- AsymLoc: Towards Asymmetric Feature Matching for Efficient Visual Localization. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Omama_AsymLoc_Towards_Asymmetric_Feature_Matching_for_Efficient_Visual_Localization_CVPR_2026_paper.html)] [**`data.`**] [**`dep.`**]
- BiFM: Bidirectional Flow Matching for Few-Step Image Editing and Generation. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Dai_BiFM_Bidirectional_Flow_Matching_for_Few-Step_Image_Editing_and_Generation_CVPR_2026_paper.html)] [**`dep.`**]
- BluRef: Unsupervised Image Deblurring with Dense-Matching References. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Pham_BluRef_Unsupervised_Image_Deblurring_with_Dense-Matching_References_CVPR_2026_paper.html)]
- BUSSARD: Normalizing Flows for Bijective Universal Scene-Specific Anomalous Relationship Detection. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Schween_BUSSARD_Normalizing_Flows_for_Bijective_Universal_Scene-Specific_Anomalous_Relationship_Detection_CVPR_2026_paper.html)] [[CODE](https://github.com/mschween/BUSSARD)] [**`data.`**] [**`dep.`**]
- Can We Build Scene Graphs, Not Classify Them? FlowSG: Progressive Image-Conditioned Scene Graph Generation with Flow Matching. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Hu_Can_We_Build_Scene_Graphs_Not_Classify_Them_FlowSG_Progressive_CVPR_2026_paper.html)] [**`dep.`**]
- C-GenReg: Training-Free 3D Point Cloud Registration by Multi-View-Consistent Geometry-to-Image Generation with Probabilistic Modalities Fusion. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Haitman_C-GenReg_Training-Free_3D_Point_Cloud_Registration_by_Multi-View-Consistent_Geometry-to-Image_Generation_CVPR_2026_paper.html)] [**`pc.`**] [**`dep.`**]
- Copy-Transform-Paste: Zero-Shot Object-Object Alignment Guided by Vision-Language and Geometric Constraints. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Gatenyo_Copy-Transform-Paste_Zero-Shot_Object-Object_Alignment_Guided_by_Vision-Language_and_Geometric_Constraints_CVPR_2026_paper.html)] [**`pc.`**] [**`data.`**] [**`dep.`**]
- CRFT: Consistent-Recurrent Feature Flow Transformer for Cross-Modal Image Registration. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Liu_CRFT_Consistent-Recurrent_Feature_Flow_Transformer_for_Cross-Modal_Image_Registration_CVPR_2026_paper.html)] [[CODE](https://github.com/NEU-Liuxuecong/CRFT)] [**`medi.`**] [**`rs.`**] [**`dep.`**] [**`oth.`**]
- Cross-Instance Gaussian Splatting Registration via Geometry-Aware Feature-Guided Alignment. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Amoyal_Cross-Instance_Gaussian_Splatting_Registration_via_Geometry-Aware_Feature-Guided_Alignment_CVPR_2026_paper.html)] [**`oth.`**]
- Depth Any Panoramas: A Foundation Model for Panoramic Depth Estimation. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Lin_Depth_Any_Panoramas_A_Foundation_Model_for_Panoramic_Depth_Estimation_CVPR_2026_paper.html)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Disentangle-then-Align: Non-Iterative Hybrid Multimodal Image Registration via Cross-Scale Feature Disentanglement. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_Disentangle-then-Align_Non-Iterative_Hybrid_Multimodal_Image_Registration_via_Cross-Scale_Feature_Disentanglement_CVPR_2026_paper.html)] [**`medi.`**] [**`dep.`**] [**`oth.`**]
- DualReg: Dual-Space Filtering and Reinforcement for Rigid Registration. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Li_DualReg_Dual-Space_Filtering_and_Reinforcement_for_Rigid_Registration_CVPR_2026_paper.html)]
- Dynamic Stream Network for Combinatorial Explosion Problem in Deformable Medical Image Registration. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Bi_Dynamic_Stream_Network_for_Combinatorial_Explosion_Problem_in_Deformable_Medical_CVPR_2026_paper.html)] [**`medi.`**]
- Efficient All-Pairs Correlation Volume Sampling for Optical Flow Estimation. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Briedis_Efficient_All-Pairs_Correlation_Volume_Sampling_for_Optical_Flow_Estimation_CVPR_2026_paper.html)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Exploring 6D Object Pose Estimation with Deformation. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Liu_Exploring_6D_Object_Pose_Estimation_with_Deformation_CVPR_2026_paper.html)] [**`pc.`**] [**`data.`**]
- Fast-FoundationStereo: Real-Time Zero-Shot Stereo Matching. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Wen_Fast-FoundationStereo_Real-Time_Zero-Shot_Stereo_Matching_CVPR_2026_paper.html)] [**`dep.`**] [**`oth.`**]
- Feed-forward Gaussian Registration for Head Avatar Creation and Editing. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Prinzler_Feed-forward_Gaussian_Registration_for_Head_Avatar_Creation_and_Editing_CVPR_2026_paper.html)] [**`dep.`**]
- Flow4DGS-SLAM: Optical Flow-Guided 4D Gaussian Splatting SLAM. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_Flow4DGS-SLAM_Optical_Flow-Guided_4D_Gaussian_Splatting_SLAM_CVPR_2026_paper.html)] [**`pc.`**] [**`oth.`**]
- FlowDIS: Language-Guided Dichotomous Image Segmentation with Flow Matching. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Sargsyan_FlowDIS_Language-Guided_Dichotomous_Image_Segmentation_with_Flow_Matching_CVPR_2026_paper.html)] [[CODE](https://github.com/Picsart-AI-Research/FlowDIS)] [**`medi.`**] [**`data.`**]
- FlowFM: Advancing Dark Optical Flow Estimation with Flow Matching. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Zuo_FlowFM_Advancing_Dark_Optical_Flow_Estimation_with_Flow_Matching_CVPR_2026_paper.html)] [**`oth.`**]
- FlowPalm: Optical Flow Driven Non-Rigid Deformation for Geometrically Diverse Palmprint Generation. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Zou_FlowPalm_Optical_Flow_Driven_Non-Rigid_Deformation_for_Geometrically_Diverse_Palmprint_CVPR_2026_paper.html)] [**`data.`**] [**`oth.`**]
- Frequency-Aware Flow Matching for High-Quality Image Generation. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Ren_Frequency-Aware_Flow_Matching_for_High-Quality_Image_Generation_CVPR_2026_paper.html)]
- From Contrast to Consistency: Rethinking Event-based Continuous-Time Optical Flow Estimation. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Hu_From_Contrast_to_Consistency_Rethinking_Event-based_Continuous-Time_Optical_Flow_Estimation_CVPR_2026_paper.html)] [**`dep.`**] [**`oth.`**]
- From Feature Learning to Spectral Basis Learning: A Unifying and Flexible Framework for Efficient and Robust Shape Matching. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Luo_From_Feature_Learning_to_Spectral_Basis_Learning_A_Unifying_and_CVPR_2026_paper.html)] [[CODE](https://github.com/LuoFeifan77/Unsupervised-Spectral-Basis-Learning)] [**`dep.`**]
- FUSER: Feed-Forward Multiview 3D Registration Transformer and SE(3)$N$ Diffusion Refinement. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Jiang_FUSER_Feed-Forward_Multiview_3D_Registration_Transformer_and_SE3N_Diffusion_Refinement_CVPR_2026_paper.html)] [**`pc.`**] [**`dep.`**]
- FusionRegister: Every Infrared and Visible Image Fusion Deserves Registration. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Bian_FusionRegister_Every_Infrared_and_Visible_Image_Fusion_Deserves_Registration_CVPR_2026_paper.html)]
- Generalized-CVO: Fast and Correspondence-Free Local Point Cloud Registration with Second Order Riemannian Optimization. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_Generalized-CVO_Fast_and_Correspondence-Free_Local_Point_Cloud_Registration_with_Second_CVPR_2026_paper.html)] [**`pc.`**]
- GeniNav: Generative Model Driven Image-Goal Navigation via Imagination-Guided Consistency Flow Matching. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Chen_GeniNav_Generative_Model_Driven_Image-Goal_Navigation_via_Imagination-Guided_Consistency_Flow_CVPR_2026_paper.html)]
- GM-R2: Generative Matching Learning for Unsupervised Geometric Representation and Registration. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Jiang_GM-R2_Generative_Matching_Learning_for_Unsupervised_Geometric_Representation_and_Registration_CVPR_2026_paper.html)]
- GS-ASM: 2DGS-Supervised Active Stereo Matching. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Wu_GS-ASM_2DGS-Supervised_Active_Stereo_Matching_CVPR_2026_paper.html)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Hg-I2P: Bridging Modalities for Generalizable Image-to-Point-Cloud Registration via Heterogeneous Graphs. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/An_Hg-I2P_Bridging_Modalities_for_Generalizable_Image-to-Point-Cloud_Registration_via_Heterogeneous_Graphs_CVPR_2026_paper.html)] [[CODE](https://github.com/anpei96/hg-i2p-demo)] [**`pc.`**] [**`data.`**]
- LAOF: Robust Latent Action Learning with Optical Flow Constraints. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Bu_LAOF_Robust_Latent_Action_Learning_with_Optical_Flow_Constraints_CVPR_2026_paper.html)] [**`dep.`**] [**`oth.`**]
- Learning Diffeomorphism for Medical Image Registration with Time-Embedded Architectures Using Semigroup Regularization. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Matinkia_Learning_Diffeomorphism_for_Medical_Image_Registration_with_Time-Embedded_Architectures_Using_CVPR_2026_paper.html)] [**`medi.`**]
- Lite Any Stereo: Efficient Zero-Shot Stereo Matching. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Jing_Lite_Any_Stereo_Efficient_Zero-Shot_Stereo_Matching_CVPR_2026_paper.html)] [**`dep.`**] [**`oth.`**]
- Match-and-Fuse: Consistent Generation from Unstructured Image Sets. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Feingold_Match-and-Fuse_Consistent_Generation_from_Unstructured_Image_Sets_CVPR_2026_paper.html)]
- MHopReg: Efficient Hierarchical Multi-Hop Graph Search for Point Cloud Registration. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Wu_MHopReg_Efficient_Hierarchical_Multi-Hop_Graph_Search_for_Point_Cloud_Registration_CVPR_2026_paper.html)] [**`pc.`**]
- MMVIP: A Visible-infrared Paired Dataset for Multi-weather Marine Vision. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Yin_MMVIP_A_Visible-infrared_Paired_Dataset_for_Multi-weather_Marine_Vision_CVPR_2026_paper.html)] [[CODE](https://github.com/yyppptjr/MMVIP)] [**`data.`**]
- More than the Sum: Panorama-Language Models for Adverse Omni-Scenes. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Fan_More_than_the_Sum_Panorama-Language_Models_for_Adverse_Omni-Scenes_CVPR_2026_paper.html)] [[CODE](https://github.com/InSAI-Lab/PanoVQA)] [**`data.`**] [**`oth.`**]
- MorphSeek: Fine-grained Latent Representation-Level Policy Optimization for Deformable Image Registration. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_MorphSeek_Fine-grained_Latent_Representation-Level_Policy_Optimization_for_Deformable_Image_Registration_CVPR_2026_paper.html)] [**`medi.`**] [**`pc.`**] [**`dep.`**] [**`oth.`**]
- MOSAIC-GS: Monocular Scene Reconstruction via Advanced Initialization for Complex Dynamic Environments. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Morkva_MOSAIC-GS_Monocular_Scene_Reconstruction_via_Advanced_Initialization_for_Complex_Dynamic_CVPR_2026_paper.html)] [**`oth.`**]
- OneOcc: Semantic Occupancy Prediction for Legged Robots with a Single Panoramic Camera. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Shi_OneOcc_Semantic_Occupancy_Prediction_for_Legged_Robots_with_a_Single_CVPR_2026_paper.html)] [**`medi.`**] [**`pc.`**] [**`oth.`**]
- Optical Flow Matching: Reframing Optical Flow as Continuous Transport Dynamics. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Luo_Optical_Flow_Matching_Reframing_Optical_Flow_as_Continuous_Transport_Dynamics_CVPR_2026_paper.html)] [**`oth.`**]
- Pano360: Perspective to Panoramic Vision with Geometric Consistency. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Zhu_Pano360_Perspective_to_Panoramic_Vision_with_Geometric_Consistency_CVPR_2026_paper.html)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- PiLoT: Neural Pixel-to-3D Registration for UAV-based Ego and Target Geo-localization. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Cheng_PiLoT_Neural_Pixel-to-3D_Registration_for_UAV-based_Ego_and_Target_Geo-localization_CVPR_2026_paper.html)] [[CODE](https://github.com/Choyaa/PiLoT)] [**`rs.`**] [**`pc.`**] [**`data.`**]
- Pip-Stereo: Progressive Iterations Pruner for Iterative Optimization based Stereo Matching. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Zheng_Pip-Stereo_Progressive_Iterations_Pruner_for_Iterative_Optimization_based_Stereo_Matching_CVPR_2026_paper.html)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- PointCNN++: Performant Convolution on Native Points. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Li_PointCNN_Performant_Convolution_on_Native_Points_CVPR_2026_paper.html)] [**`pc.`**]
- PromptStereo: Zero-Shot Stereo Matching via Structure and Motion Prompts. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_PromptStereo_Zero-Shot_Stereo_Matching_via_Structure_and_Motion_Prompts_CVPR_2026_paper.html)] [**`dep.`**] [**`oth.`**]
- ReFlow: Self-correction Motion Learning for Dynamic Scene Reconstruction. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Liang_ReFlow_Self-correction_Motion_Learning_for_Dynamic_Scene_Reconstruction_CVPR_2026_paper.html)] [**`oth.`**]
- Registration-Free Learnable Multi-View Capture of Faces in Dense Semantic Correspondence. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Filntisis_Registration-Free_Learnable_Multi-View_Capture_of_Faces_in_Dense_Semantic_Correspondence_CVPR_2026_paper.html)] [**`dep.`**]
- Rethinking 2D-3D Registration: A Novel Network for High-Value Zone Selection and Representation Consistency Alignment. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Cheng_Rethinking_2D-3D_Registration_A_Novel_Network_for_High-Value_Zone_Selection_CVPR_2026_paper.html)] [**`pc.`**]
- Revisiting Model Stitching In the Foundation Model Era. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Mai_Revisiting_Model_Stitching_In_the_Foundation_Model_Era_CVPR_2026_paper.html)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Scalable Feature Matching via State Space Modeling and Sparse Correlation. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Choo_Scalable_Feature_Matching_via_State_Space_Modeling_and_Sparse_Correlation_CVPR_2026_paper.html)] [[CODE](https://github.com/Band-127/SLiM)] [**`dep.`**]
- Scaling Multi-Identity Consistency for Image Customization via Multi-to-Multi Matching Paradigm. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Cheng_Scaling_Multi-Identity_Consistency_for_Image_Customization_via_Multi-to-Multi_Matching_Paradigm_CVPR_2026_paper.html)] [[CODE](https://github.com/bytedance/UMO)] [**`data.`**] [**`dep.`**]
- SEA-Flow3D: Simplified, Efficient, and Accurate Scene Flow via Spatial Vector Sampling and Multi-scale Refinement. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Ling_SEA-Flow3D_Simplified_Efficient_and_Accurate_Scene_Flow_via_Spatial_Vector_CVPR_2026_paper.html)] [[CODE](https://github.com/HanLingsgjk/SEAFLOW3D)] [**`oth.`**]
- Stitch-a-Demo: Creating Video Demonstrations from Multistep Descriptions. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Wu_Stitch-a-Demo_Creating_Video_Demonstrations_from_Multistep_Descriptions_CVPR_2026_paper.html)] [**`oth.`**]
- STiTch: Semantic Transition and Transportation in Collaboration for Training-Free Zero-Shot Composed Image Retrieval. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Li_STiTch_Semantic_Transition_and_Transportation_in_Collaboration_for_Training-Free_Zero-Shot_CVPR_2026_paper.html)] [**`dep.`**] [**`oth.`**]
- SuP: Sub-cloud Driven Point Cloud Registration. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Fung_SuP_Sub-cloud_Driven_Point_Cloud_Registration_CVPR_2026_paper.html)] [**`pc.`**]
- TeFlow: Enabling Multi-frame Supervision for Self-Supervised Feed-forward Scene Flow Estimation. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_TeFlow_Enabling_Multi-frame_Supervision_for_Self-Supervised_Feed-forward_Scene_Flow_Estimation_CVPR_2026_paper.html)] [[CODE](https://github.com/Kin-Zhang/TeFlow)] [**`dep.`**] [**`oth.`**]
- TextFM: Robust Semi-dense Feature Matching with Language Guidance. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Zheng_TextFM_Robust_Semi-dense_Feature_Matching_with_Language_Guidance_CVPR_2026_paper.html)] [**`data.`**] [**`dep.`**]
- U2Flow: Uncertainty-Aware Unsupervised Optical Flow Estimation. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Sun_U2Flow_Uncertainty-Aware_Unsupervised_Optical_Flow_Estimation_CVPR_2026_paper.html)] [**`oth.`**]
- What Makes Good Synthetic Training Data for Zero-Shot Stereo Matching?. [[PUB](https://openaccess.thecvf.com/content/CVPR2026/html/Yan_What_Makes_Good_Synthetic_Training_Data_for_Zero-Shot_Stereo_Matching_CVPR_2026_paper.html)] [**`data.`**] [**`oth.`**]

### ECCV
- AdaBridge-SR: Adaptive Bridge Matching for Real-World Image Super-Resolution. [[PUB](https://doi.org/10.1007/978-3-032-37461-5_33)] [**`nat.`**]
- AnyMatch: Supercharging Universal Multi-modal Image Matching with Large-Scale Single-View Images. [[PUB](https://doi.org/10.1007/978-3-032-37718-0_12)] [**`nat.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- BLASt3R : Bundle Adjustment of Any Image Set with Multi-view Matching and Monocular priors. [[PUB](https://doi.org/10.1007/978-3-032-37086-0_34)]
- CasaMaestro: Multi-view Panoramas for House-Scale 3D Reconstruction. [[PUB](https://doi.org/10.1007/978-3-032-37252-9_12)] [**`pc.`**]
- DiTailed: Ensuring Visual Object Consistency in Text-Image-to-Image Flow Matching Models. [[PUB](https://doi.org/10.1007/978-3-032-37041-9_29)] [**`data.`**]
- Ex-Sim(3)-Reg: 2D-3D Correspondence Pruning via Extended Sim(3) Registration. [[PUB](https://doi.org/10.1007/978-3-032-37261-1_33)] [**`dep.`**]
- FlowCIR: Semantic Transport via Flow Matching for Zero-Shot Composed Image Retrieval. [[PUB](https://doi.org/10.1007/978-3-032-37038-9_10)]
- FlowInOne: Unifying Multimodal Generation as Image-in, Image-Out Flow Matching. [[PUB](https://doi.org/10.1007/978-3-032-37592-6_14)] [**`data.`**]
- FlowPainter: Inpainting Optical Flow via Confidence-Guided Completion. [[PUB](https://doi.org/10.1007/978-3-032-37324-3_26)] [**`oth.`**]
- Flow Straight to Reality: Perceptually Consistent Flow Matching for Efficient Image Restoration. [[PUB](https://doi.org/10.1007/978-3-032-37718-0_14)] [**`dep.`**]
- Foundation-Guided Representation Alignment for Multimodal Medical Image Registration. [[PUB](https://doi.org/10.1007/978-3-032-37435-6_28)] [**`medi.`**]
- FreeFlow: A Bias-Free Hierarchical Transformer for Optical Flow Estimation. [[PUB](https://doi.org/10.1007/978-3-032-37132-4_11)] [**`dep.`**] [**`oth.`**]
- GraphCPD: Coherent Point Drift for Point Cloud Registration via Graph Signal Processing. [[PUB](https://doi.org/10.1007/978-3-032-37602-2_23)] [**`pc.`**]
- Graph-GSReg: Leveraging 3D Scene Graphs for Gaussian Splatting Registration. [[PUB](https://doi.org/10.1007/978-3-032-37135-5_26)]
- MegaFlow: Zero-Shot Large Displacement Optical Flow. [[PUB](https://doi.org/10.1007/978-3-032-37321-2_19)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- OCA: ODE-Driven Cross-Attention for Image-to-Point-Cloud Registration. [[PUB](https://doi.org/10.1007/978-3-032-37718-0_16)] [**`data.`**] [**`dep.`**]
- On the Real-World Generalisability of Optical Flow Models. [[PUB](https://doi.org/10.1007/978-3-032-36839-3_20)] [**`data.`**] [**`oth.`**]
- Parsimonious Flow Matching for Efficient Image Generation. [[PUB](https://doi.org/10.1007/978-3-032-37383-0_25)]
- PGCR: Pose-Geometry Coupled Reasoning for Image-to-Point Cloud Registration. [[PUB](https://doi.org/10.1007/978-3-032-37032-7_36)] [**`pc.`**]
- Pixel-Wise Geo-Registration of Drone Images. [[PUB](https://doi.org/10.1007/978-3-032-37422-6_5)] [**`rs.`**] [**`pc.`**] [**`data.`**] [**`oth.`**]
- RBE-Flow: Recurrent Bayesian Estimation on Feature Manifolds for Cross-Modal Registration. [[PUB](https://doi.org/10.1007/978-3-032-37242-0_18)] [[CODE](https://github.com/NEU-Liuxuecong/RBE-Flow)] [**`rs.`**] [**`dep.`**]
- RegHead: Non-humanoid Head Blendshapes via Feed-Forward Registration. [[PUB](https://doi.org/10.1007/978-3-032-37029-7_13)] [**`data.`**] [**`dep.`**]
- Register Any Point: Scaling 3D Point Cloud Registration by Flow Matching. [[PUB](https://doi.org/10.1007/978-3-032-37369-4_2)] [**`pc.`**]
- Revisiting Avatar-as-Image: High-Fidelity Registration is All You Need. [[PUB](https://doi.org/10.1007/978-3-032-37627-5_6)] [**`pc.`**] [**`dep.`**]
- RTE-FM-Dehazer: Radiative Transfer Equation Inspired Flow Matching for Real-World Image Dehazing. [[PUB](https://doi.org/10.1007/978-3-032-37026-6_22)] [**`nat.`**]
- SHReg: Strictly Rotation-Equivariant Point Cloud Registration via Spherical Harmonics. [[PUB](https://doi.org/10.1007/978-3-032-37138-6_19)] [**`pc.`**] [**`dep.`**]
- SLAIR: Structured Latent Flow Matching for All-in-One Image Restoration. [[PUB](https://doi.org/10.1007/978-3-032-37517-9_3)]
- Stitched Embeddings: A Unified Latent Space for 3D Garments and 2D Patterns. [[PUB](https://doi.org/10.1007/978-3-032-37041-9_13)]
- Structured SIR: Efficient and Expressive Importance-Weighted Inference for High-Dimensional Image Registration. [[PUB](https://doi.org/10.1007/978-3-032-37095-2_18)] [**`medi.`**]
- Triangular Consistency as a Universal Constraint for Learning Optical Flow. [[PUB](https://doi.org/10.1007/978-3-032-37261-1_8)] [**`oth.`**]
- Tuning Real-World Image Restoration at Inference: A Test-Time Scaling Paradigm for Flow Matching Models. [[PUB](https://doi.org/10.1007/978-3-032-37553-7_10)] [**`nat.`**]
- Two-Parameter Flow Map Learning for Continuous-Time Diffeomorphic Image Registration. [[PUB](https://doi.org/10.1007/978-3-032-37429-5_13)]
- UniStitch: Unifying Semantic and Geometric Features for Image Stitching. [[PUB](https://doi.org/10.1007/978-3-032-37010-5_25)] [**`dep.`**] [**`oth.`**]
- Unsupervised Point Cloud Registration via Training-Time Semantic Guidance. [[PUB](https://doi.org/10.1007/978-3-032-37464-6_26)] [**`pc.`**]
- WiFlow: Estimating Optical Flow Using WiFi Channel State Information. [[PUB](https://doi.org/10.1007/978-3-032-37350-2_24)] [**`data.`**] [**`oth.`**]
- XPos3R: Cross-Modal Transformer for Intraoperative 2D/3D Registration. [[PUB](https://doi.org/10.1007/978-3-032-37032-7_23)] [**`medi.`**] [**`pc.`**] [**`dep.`**]

### ICLR
- A Scalable Distributed Framework for Multimodal GigaVoxel Image Registration. [[PUB](https://proceedings.iclr.cc/paper_files/paper/2026/hash/c242f2b7f60d8c685b6481939330e241-Abstract-Conference.html)] [**`medi.`**] [**`pc.`**] [**`data.`**] [**`dep.`**]
- ARFlow: Auto-regressive Optical Flow Estimation for Arbitrary-Length Videos via Progressive Next-Frame Forecasting. [[PUB](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d3408794e41dd23e34634344d662f5e9-Abstract-Conference.html)] [**`oth.`**]
- Beyond Uniformity: Regularizing Implicit Neural Representations through a Lipschitz Lens. [[PUB](https://openreview.net/pdf?id=REEdaR0zqj)] [**`medi.`**] [**`dep.`**]
- Bures-Wasserstein Flow Matching for Graph Generation. [[PUB](https://openreview.net/pdf?id=5Bl5qf3fON)]
- Credit-Budgeted ICPC-Style Coding: When Agents Must Pay for Every Decision. [[PUB](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8bd5148caced2d73cea7b6961a874a49-Abstract-Conference.html)] [**`data.`**]
- DeepFRC: An End-to-End Deep Learning Model for Functional Registration and Classification. [[PUB](https://proceedings.iclr.cc/paper_files/paper/2026/hash/204810b414d4971c4bfccf7eb3422ecc-Abstract-Conference.html)] [**`dep.`**]
- FlowAD: Ego-Scene Interactive Modeling for Autonomous Driving. [[PUB](https://openreview.net/pdf?id=m4JpoJRgAr)] [**`dep.`**] [**`oth.`**]
- Functional MRI Time Series Generation via Wavelet-Based Image Transform and Spectral Flow Matching for Brain Disorder Identification. [[PUB](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ad9804eed175610302917a0c21ab9b52-Abstract-Conference.html)] [[CODE](https://github.com/htew0001/DSFM.git)] [**`medi.`**]
- Generative View Stitching. [[PUB](https://openreview.net/pdf?id=fpQpQbFPCU)] [[CODE](https://github.com/andrewsonga/generative_view_stitching)] [**`dep.`**] [**`oth.`**]
- HDR-NSFF: High Dynamic Range Neural Scene Flow Fields. [[PUB](https://openreview.net/pdf?id=MoRmmDiKAo)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- KLAS: Using Similarity to Stitch Neural Networks for Improved Accuracy-Efficiency Tradeoffs. [[PUB](https://openreview.net/pdf?id=iTaQmRWa7Y)] [**`dep.`**] [**`oth.`**]
- Loc$^{2}$: Interpretable Cross-View Localization via Depth-Lifted Local Feature Matching. [[PUB](https://openreview.net/pdf?id=2ciXKn2UlS)] [**`rs.`**] [**`pc.`**] [**`dep.`**]
- MOSAIC: Multi-Subject Personalized Generation via Correspondence-Aware Alignment and Disentanglement. [[PUB](https://openreview.net/pdf?id=7AH0y1OtnC)] [[CODE](https://github.com/bytedance-fanqie-ai/MOSAIC)] [**`data.`**] [**`oth.`**]
- Multimodal Aligned Semantic Knowledge for Unpaired Image-text Matching. [[PUB](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e48fa1c4f08fd1ae35d5df8352c3106d-Abstract-Conference.html)]
- Nef-Net v2: Adapting Electrocardio Panorama in the wild. [[PUB](https://openreview.net/pdf?id=JzZhhhxniR)] [[CODE](https://github.com/HKUSTGZ-ML4Health-Lab/NEFNET-v2)] [**`medi.`**] [**`data.`**] [**`oth.`**]
- Purrception: Variational Flow Matching for Vector-Quantized Image Generation. [[PUB](https://proceedings.iclr.cc/paper_files/paper/2026/hash/9d8cf1247786d6dfeefeeb53b8b5f6d7-Abstract-Conference.html)]
- RayI2P: Learning Rays for Image-to-Point Cloud Registration. [[PUB](https://proceedings.iclr.cc/paper_files/paper/2026/hash/49f42aafbcce59b2665640cb9f3d794f-Abstract-Conference.html)] [**`pc.`**]
- Reliable Evaluation of MRI Motion Correction: Dataset and Insights. [[PUB](https://proceedings.iclr.cc/paper_files/paper/2026/hash/090298ec38fee9b8ced6dad1e1c3a7d8-Abstract-Conference.html)] [**`medi.`**] [**`data.`**] [**`dep.`**]
- RobustSpring: Benchmarking Robustness to Image Corruptions for Optical Flow, Scene Flow and Stereo. [[PUB](https://proceedings.iclr.cc/paper_files/paper/2026/hash/5892bfd54d762b9da1d2c513aef3df42-Abstract-Conference.html)] [**`data.`**] [**`oth.`**]
- SenseFlow: Scaling Distribution Matching for Flow-based Text-to-Image Distillation. [[PUB](https://proceedings.iclr.cc/paper_files/paper/2026/hash/94a98f4338b6e5fba81344f961bac8e5-Abstract-Conference.html)] [[CODE](https://github.com/XingtongGe/SenseFlow)] [**`data.`**] [**`dep.`**]
- Text-to-3D by Stitching a Multi-view Reconstruction Network to a Video Generator. [[PUB](https://proceedings.iclr.cc/paper_files/paper/2026/hash/40121c4f72e384c6d1d2c1366c39b57e-Abstract-Conference.html)] [**`oth.`**]
- Unified Brain Surface and Volume Registration. [[PUB](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d64740dd69bcc90ba225a182984b81ba-Abstract-Conference.html)] [**`medi.`**]
- WAFT: Warping-Alone Field Transforms for Optical Flow. [[PUB](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ff2853ed92a6e6983ecccd9c922a42d2-Abstract-Conference.html)] [[CODE](https://github.com/princeton-vl/WAFT)] [**`oth.`**]

### AAAI
- Adaptive Agent Selection and Interaction Network for Image-to-Point Cloud Registration. [[PUB](https://doi.org/10.1609/aaai.v40i5.37329)]
- AerialFusion: Co-Motion-Driven Unified Registration and Fusion on Multi-modal Data Streams from Aerial View. [[PUB](https://doi.org/10.1609/aaai.v40i10.37810)]
- A Hybrid Space Model for Misaligned Multi-modality Image Fusion. [[PUB](https://doi.org/10.1609/aaai.v40i13.38078)] [**`dep.`**]
- Ambiguity-aware Truncated Flow Matching for Ambiguous Medical Image Segmentation. [[PUB](https://doi.org/10.1609/aaai.v40i8.37532)]
- BAT: Learning Event-based Optical Flow with Bidirectional Adaptive Temporal Correlation. [[PUB](https://doi.org/10.1609/aaai.v40i13.38100)]
- Cheating Stereo Matching in Full-Scale: Physical Adversarial Attack Against Binocular Depth Estimation in Autonomous Driving. [[PUB](https://doi.org/10.1609/aaai.v40i16.38320)] [**`dep.`**] [**`oth.`**]
- Class-Partitioned VQ-VAE and Latent Flow Matching for Point Cloud Scene Generation. [[PUB](https://doi.org/10.1609/aaai.v40i5.37352)] [**`pc.`**] [**`dep.`**]
- Collaborative Feature Matching with Progressive Correspondence Learning. [[PUB](https://doi.org/10.1609/aaai.v40i9.37669)] [**`dep.`**]
- Deformable Polygonal Flow Matching with Informed Priors and Hierarchical Graph Constraints. [[PUB](https://doi.org/10.1609/aaai.v40i26.39287)]
- DFMN: A Dual-feet Matching Network with Hybrid Transformer-based Feature Extractor for Unsupervised Deformable Medical Image Registration. [[PUB](https://doi.org/10.1609/aaai.v40i8.37559)]
- FlowAnyTime: Efficient Fine-tuning with Intra-Inter Frame Distillation for All-Weather Optical Flow Estimation. [[PUB](https://doi.org/10.1609/aaai.v40i13.38019)]
- Generalized Geometry Encoding Volume for Real-time Stereo Matching. [[PUB](https://doi.org/10.1609/aaai.v40i9.37654)] [**`dep.`**] [**`oth.`**]
- Geometry-Aware Stereo Matching via Monocular Disparity Distribution Prior and Gradient Enhancement. [[PUB](https://doi.org/10.1609/aaai.v40i15.38253)] [**`oth.`**]
- Graph-Conditional Flow Matching for Relational Data Generation. [[PUB](https://doi.org/10.1609/aaai.v40i30.39712)] [[CODE](https://github.com/DavideScassola/graph-conditional-flow-matching)] [**`data.`**] [**`dep.`**]
- Graph Flow Matching: Enhancing Image Generation with Neighbor-Aware Flow Fields. [[PUB](https://doi.org/10.1609/aaai.v40i30.39741)]
- Intra-Image Mining and Symmetric Maximum Concept Matching for Few Shot Out-of-Distribution Detection. [[PUB](https://doi.org/10.1609/aaai.v40i4.37280)] [**`data.`**]
- LUDO: Low-Latency Understanding of Deformable Objects Using Point Cloud Occupancy Functions (Abstract Reprint). [[PUB](https://doi.org/10.1609/aaai.v40i47.41384)] [**`medi.`**] [**`pc.`**]
- Matching Policy Design for Gig Platforms with "Priority" Features. [[PUB](https://doi.org/10.1609/aaai.v40i43.40969)]
- MCI-Net: A Robust Multi-Domain Context Integration Network for Point Cloud Registration. [[PUB](https://doi.org/10.1609/aaai.v40i28.39531)]
- MosaicDoc: A Large-Scale Bilingual Benchmark for Visually Rich Document Understanding. [[PUB](https://doi.org/10.1609/aaai.v40i4.37282)] [**`data.`**] [**`dep.`**]
- Neural Graph Navigation for Intelligent Subgraph Matching. [[PUB](https://doi.org/10.1609/aaai.v40i19.38654)] [**`data.`**] [**`oth.`**]
- Physically-Informed Flow Matching with Graph Neural Networks for Complex Fluid Dynamics. [[PUB](https://doi.org/10.1609/aaai.v40i2.37072)] [**`dep.`**] [**`oth.`**]
- PMPGuard: Catching Pseudo-Matched Pairs in Remote Sensing Image-Text Retrieval. [[PUB](https://doi.org/10.1609/aaai.v40i10.37767)] [**`rs.`**] [**`data.`**] [**`dep.`**]
- RaLiFlow: Scene Flow Estimation with 4D Radar and LiDAR Point Clouds. [[PUB](https://doi.org/10.1609/aaai.v40i5.37404)] [**`pc.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- RAW-Flow: Advancing RGB-to-RAW Image Reconstruction with Deterministic Latent Flow Matching. [[PUB](https://doi.org/10.1609/aaai.v40i9.37682)]
- Repetition Makes Perfect: Recurrent Graph Neural Networks Match Message Passing Limit. [[PUB](https://doi.org/10.1609/aaai.v40i30.39707)] [**`dep.`**]
- SE360: Semantic Edit in 360° Panoramas via Hierarchical Data Construction. [[PUB](https://doi.org/10.1609/aaai.v40i16.38356)] [**`medi.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- SGAT: Learning Feature Matching with Singularity-enhanced Graph Attention Network. [[PUB](https://doi.org/10.1609/aaai.v40i15.38294)] [**`dep.`**] [**`oth.`**]
- SGPFeat: Semantic and Geometric Priors for Multi-modal Image Matching. [[PUB](https://doi.org/10.1609/aaai.v40i5.37355)]
- SOMA: Feature Gradient Enhanced Affine-Flow Matching for SAR-Optical Registration. [[PUB](https://doi.org/10.1609/aaai.v40i12.37939)]
- Symmetrical Flow Matching: Unified Image Generation, Segmentation, and Classification with Score-Based Generative Models. [[PUB](https://doi.org/10.1609/aaai.v40i4.37236)]

### IJCAI
- Similarity-Guided Structural Matching Learning for Graph Dataset Condensation. [[PUB](https://doi.org/10.24963/ijcai.2026/597)] [**`data.`**] [**`dep.`**]

### TPAMI
- Bayesian Unsupervised Disentanglement of Anatomy and Geometry for Deep Groupwise Image Registration. [[PUB](https://doi.org/10.1109/TPAMI.2025.3609521)]
- BEVTrack: Multi-View Multi-Human Registration and Tracking in the Bird&apos;s Eye View. [[PUB](https://doi.org/10.1109/TPAMI.2025.3647707)]
- ColorPCR++: Unleash the Power of Color for Point Cloud Registration Using Hypergraph Computation. [[PUB](https://doi.org/10.1109/TPAMI.2026.3694889)] [**`pc.`**]
- Consistency-Aware Spot-Guided Transformer for Accurate and Versatile Point Cloud Registration. [[PUB](https://doi.org/10.1109/TPAMI.2026.3653989)]
- DifFlow3D: Hierarchical Diffusion Models for Uncertainty-Aware 3D Scene Flow Estimation. [[PUB](https://doi.org/10.1109/TPAMI.2025.3629570)] [**`pc.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Digging Into Monocular Texture-Scale Feature Fusion for Optical Flow and Optical Expansion Estimation. [[PUB](https://doi.org/10.1109/TPAMI.2026.3725402)] [**`oth.`**]
- Distribution-to-Points Matching for Image Text Retrieval. [[PUB](https://doi.org/10.1109/TPAMI.2026.3664613)] [**`dep.`**]
- Efficient Nearest Neighbor Search Using Dynamic Programming. [[PUB](https://doi.org/10.1109/TPAMI.2025.3610211)] [**`pc.`**]
- Equivariant Bayesian Hyperspectral Imaging via Mosaiced and PAN Image Fusion. [[PUB](https://doi.org/10.1109/TPAMI.2026.3682543)] [**`rs.`**] [**`data.`**] [**`dep.`**]
- Iterative Differential Entropy Minimization (IDEM) Method for Fine Rigid Pairwise 3D Point Cloud Registration: A Focus on the Metric. [[PUB](https://doi.org/10.1109/TPAMI.2025.3647835)] [**`pc.`**]
- Joint Sparse Optical Flow Estimation and Keypoint Detection via Dual-task Imperative Learning. [[PUB](https://doi.org/10.1109/TPAMI.2025.3627192)]
- Learning Efficient Meshflow and Optical Flow From Event Cameras. [[PUB](https://doi.org/10.1109/TPAMI.2025.3615144)]
- OIF-PCR++: Point Cloud Registration via Progressive Distillation of Conditional Positional Encoding. [[PUB](https://doi.org/10.1109/TPAMI.2026.3652316)]
- PAVM: Progressive and Adaptive Variance Minimization Algorithm for Robust Registration. [[PUB](https://doi.org/10.1109/TPAMI.2025.3625992)] [**`pc.`**]
- Single Voter Spreading for Efficient Correspondence Grouping and 3D Registration. [[PUB](https://doi.org/10.1109/TPAMI.2025.3609474)]
- Spike Camera Optical Flow Estimation Based on Continuous Spike Streams. [[PUB](https://doi.org/10.1109/TPAMI.2025.3649050)] [**`oth.`**]
- Stitching Misaligned Multi-Spectral Images by Versatile Transformation: A Streamlined Solution and Applications. [[PUB](https://doi.org/10.1109/TPAMI.2026.3719795)] [**`dep.`**] [**`oth.`**]
- Structural Similarity in Deep Features: Unified Image Quality Assessment Robust to Geometrically Disparate Reference. [[PUB](https://doi.org/10.1109/TPAMI.2025.3627285)]
- Temporal Stereo Matching From Event Cameras via Joint Learning With Stereoscopic Flow. [[PUB](https://doi.org/10.1109/TPAMI.2025.3645734)] [**`oth.`**]
- Toward Free-Form Local Feature Matching. [[PUB](https://doi.org/10.1109/TPAMI.2025.3614652)]
- Toward Zero-Shot Point Cloud Registration Across Diverse Scales, Scenes, and Sensor Setups. [[PUB](https://doi.org/10.1109/TPAMI.2026.3722524)] [**`pc.`**] [**`data.`**] [**`dep.`**]

### IJCV
- Cross3DReg: A Real-world Cross-source Point Cloud Registration Benchmark. [[PUB](https://doi.org/10.1007/s11263-026-03095-5)] [**`pc.`**] [**`data.`**]
- CylindFormer: Image-to-Point Cloud Registration with Cylindrical Transformer. [[PUB](https://doi.org/10.1007/s11263-026-02747-w)]
- Deep Learning-Based Point Cloud Registration: A Comprehensive Survey and Taxonomy. [[PUB](https://doi.org/10.1007/s11263-025-02723-w)]
- DiffPano++: Scalable and Consistent Multi-View Panorama Generation with Spherical Epipolar-Aware Diffusion. [[PUB](https://doi.org/10.1007/s11263-026-02758-7)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- ICPE-FAS: Instance and Category Prompts Engineering for Generalizable Face Anti-Spoofing. [[PUB](https://doi.org/10.1007/s11263-026-02888-y)]
- IterRF: Iterative and Interpretable Mutual Enhancement for Joint Multi-Modal Image Registration and Fusion. [[PUB](https://doi.org/10.1007/s11263-026-03043-3)]
- Robust Partial-to-Partial Point Cloud Registration with Overlapping Mask Learning. [[PUB](https://doi.org/10.1007/s11263-026-02772-9)] [**`pc.`**]
- Vector-Symbolic Architecture for Event-Based Optical Flow. [[PUB](https://doi.org/10.1007/s11263-026-02951-8)] [[CODE](https://github.com/youhongzhi/VSA_For_EventOpticalFlow)] [**`dep.`**] [**`oth.`**]

### TMI
- A 3-D Cross-Modal Keypoint Descriptor for MR-US Matching and Registration. [[PUB](https://doi.org/10.1109/TMI.2026.3680352)] [[CODE](https://github.com/morozovdd/CrossKEY)] [**`medi.`**] [**`data.`**]
- Adaptive Conditional Contrast-Agnostic Deformable Image Registration With Uncertainty Estimation. [[PUB](https://doi.org/10.1109/TMI.2026.3652830)] [[CODE](https://github.com/Yinsong0510/AC-CAR)] [**`medi.`**] [**`dep.`**] [**`oth.`**]
- Biomechanics-Informed Non-Rigid Medical Image Registration With Elasticity Theories. [[PUB](https://doi.org/10.1109/TMI.2026.3665279)] [[CODE](https://github.com/ZheMin-1992/Registration_PINNs)] [**`medi.`**] [**`pc.`**] [**`dep.`**] [**`oth.`**]
- CASHNet: Context-Aware Semantics-Driven Hierarchical Network for Hybrid Diffeomorphic CT-CBCT Image Registration. [[PUB](https://doi.org/10.1109/TMI.2025.3607700)] [[CODE](https://github.com/xiaorugao999/CASHNet)]
- CIM-VTP: Correlation-Guided Image Modeling With Visual-Textual Task Prompt for Universal Medical Image Registration. [[PUB](https://doi.org/10.1109/TMI.2026.3690772)] [[CODE](https://github.com/xiehousheng/CIM-VTP)] [**`medi.`**] [**`dep.`**]
- Diff-Def: Diffusion-Generated Deformation Fields for Conditional Atlases. [[PUB](https://doi.org/10.1109/TMI.2025.3595421)]
- Dynamic Registration-Based Photoacoustic Endoscopic Temperature Imaging for Precision Interventional Thermal Therapy and Monitoring. [[PUB](https://doi.org/10.1109/TMI.2026.3668711)] [**`medi.`**]
- Efficient Large-Deformation Medical Image Registration via Recurrent Dynamic Correlation. [[PUB](https://doi.org/10.1109/TMI.2025.3630584)]
- EMORe: Motion-Robust 5D MRI Reconstruction via Expectation-Maximization-Guided Binning Correction and Outlier Rejection. [[PUB](https://doi.org/10.1109/TMI.2026.3686805)] [**`medi.`**] [**`pc.`**]
- Head Motion Correction Based on Pilot Tone Signals in MRI: A Referenceless Method. [[PUB](https://doi.org/10.1109/TMI.2026.3677132)] [**`medi.`**] [**`data.`**]
- MoE-Morph: Lightweight Pyramid Model With Heterogeneous Mixture of Experts for Deformable Medical Image Registration. [[PUB](https://doi.org/10.1109/TMI.2025.3620406)] [[CODE](https://github.com/Darlinglinlinlin/MOE_Morph)]
- Neural Optimization for Image Registration via Joint Modeling of Global Affine and Local Deformation Transformations. [[PUB](https://doi.org/10.1109/TMI.2026.3687063)] [**`medi.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Overlap-Aware Online-Adaptive Non-Rigid Registration of Intraoperative Tissue in Minimally Invasive Surgery. [[PUB](https://doi.org/10.1109/TMI.2025.3620746)] [[CODE](https://github.com/AIGCer0807/OANRM)] [**`medi.`**]
- Temporal Conditioning for Longitudinal Brain MRI Registration and Aging Analysis. [[PUB](https://doi.org/10.1109/TMI.2026.3674458)] [**`medi.`**] [**`dep.`**] [**`oth.`**]

### MIA
- ARDMR: Adaptive recursive inference and representation disentanglement for multimodal large deformation registration. [[PUB](https://doi.org/10.1016/j.media.2025.103844)] [[CODE](https://github.com/ybby2020/ARDMR_MIA)]
- Beyond the LUMIR challenge: The pathway to foundational registration models. [[PUB](https://doi.org/10.1016/j.media.2026.104175)] [**`medi.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- BIASNet: A bidirectional feature alignment and semantics-guided network for weakly-supervised medical image registration. [[PUB](https://doi.org/10.1016/j.media.2025.103913)] [[CODE](https://github.com/xiehousheng/BIASNet)]
- BundleWarp: Enhancing white matter tractometry and morphometry with precise neuronal mapping using streamline-based nonlinear registration. [[PUB](https://doi.org/10.1016/j.media.2026.104114)]
- Calibration-free 3D-2D surface registration for image guided intervention. [[PUB](https://doi.org/10.1016/j.media.2026.104092)]
- Contrastive Discrepancy: A label-free metric for deformable image registration supporting testing-time hyperparameter selection. [[PUB](https://doi.org/10.1016/j.media.2026.104210)] [**`medi.`**]
- Data-driven registration and modeling of brain deformation for image-guided neurosurgery. [[PUB](https://doi.org/10.1016/j.media.2026.104217)] [**`medi.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Deformable image registration for self-supervised cardiac phase detection in cardiac magnetic resonance images of patients with various diseases. [[PUB](https://doi.org/10.1016/j.media.2026.104142)] [[CODE](https://github.com/Cardio-AI/cmr-multi-view-phase-detection.git)] [**`medi.`**] [**`dep.`**]
- DVAP-Reg: Dual-view anatomical prior-driven cross-dimensional registration for spinal surgery navigation. [[PUB](https://doi.org/10.1016/j.media.2025.103930)] [[CODE](https://github.com/TMMU-KLPOP/DVAP-Reg)]
- Effective registration-free dual-phase segmentation for pancreas and pancreatic mass via symmetrical selective feature integration. [[PUB](https://doi.org/10.1016/j.media.2026.104116)] [**`medi.`**] [**`dep.`**]
- FlowLet: Conditional 3D brain MRI synthesis using wavelet flow matching. [[PUB](https://doi.org/10.1016/j.media.2026.104161)] [**`medi.`**] [**`dep.`**]
- From model based to learned regularization in medical image registration: A comprehensive review. [[PUB](https://doi.org/10.1016/j.media.2025.103854)]
- GAGM: Geometry-aware graph matching framework for weakly supervised gyral hinge correspondence. [[PUB](https://doi.org/10.1016/j.media.2025.103820)] [[CODE](https://github.com/ZhibinHe/GAGM)]
- ISDR-Net: Interpretable Self-Supervised Differentiable Rendering Network for monocular dynamic sensor-head pose tracking and registration. [[PUB](https://doi.org/10.1016/j.media.2026.104084)] [**`dep.`**]
- Iterative learning for joint image denoising and motion artifact correction of 3D brain MRI. [[PUB](https://doi.org/10.1016/j.media.2025.103872)]
- Learning dual-scale context with overlap awareness for keypoint-driven partial-overlap medical image registration. [[PUB](https://doi.org/10.1016/j.media.2026.104100)] [**`medi.`**]
- ModeTv2: GPU-accelerated motion decomposition transformer for pairwise optimization in medical image registration. [[PUB](https://doi.org/10.1016/j.media.2025.103862)]
- NeuralBoneReg: An instance-specific label-free point cloud-based method for multi-modal bone surface registration. [[PUB](https://doi.org/10.1016/j.media.2026.104133)] [**`medi.`**] [**`pc.`**] [**`data.`**] [**`dep.`**]
- OphMatcher: Uncertainty-aware self-training on ophthalmic surgical videos for anatomy-constrained matching and intraoprative navigation. [[PUB](https://doi.org/10.1016/j.media.2026.104057)] [**`medi.`**]
- PIVOTS: Aligning unseen structures using preoperative to intraoperative volume-to-surface registration for liver navigation. [[PUB](https://doi.org/10.1016/j.media.2026.104139)] [**`medi.`**] [**`pc.`**] [**`data.`**] [**`dep.`**]
- Robust non-rigid image-to-patient registration for contactless dynamic thoracic tumor localization using recursive deformable diffusion models. [[PUB](https://doi.org/10.1016/j.media.2026.103948)]
- Spatio-temporal registration of multi-perspective 3D echocardiography for improved strain estimation. [[PUB](https://doi.org/10.1016/j.media.2025.103791)] [**`medi.`**]
- Two-stage robust 3D CTA-2D DSA alignment via vascular-aware rigid and pyramid-based hierarchical non-rigid registration. [[PUB](https://doi.org/10.1016/j.media.2026.104150)] [**`medi.`**] [**`dep.`**]
- Unsupervised learning of spatially varying regularization for diffeomorphic image registration. [[PUB](https://doi.org/10.1016/j.media.2025.103887)] [**`dep.`**]
- Unsupervised multimodal surface registration with geometric deep learning. [[PUB](https://doi.org/10.1016/j.media.2025.103821)] [[CODE](https://github.com/mohamedasuliman/GeoMorph)]
- UTMorph: A hybrid CNN-transformer network for weakly-supervised multimodal image registration in biopsy puncture. [[PUB](https://doi.org/10.1016/j.media.2026.103938)] [[CODE](https://github.com/Prps7/UTMorph)]
- Vision foundation model for 3D magnetic resonance imaging segmentation, classification, and registration. [[PUB](https://doi.org/10.1016/j.media.2026.103992)]

### MICCAI
- All-in-One Augmented Reality Guided Head and Neck Tumor Resection. [[PUB](https://doi.org/10.1007/978-3-032-38236-8_3)] [**`medi.`**] [**`pc.`**]
- Angio-Stitch: An Unsupervised Coarse-to-Fine Framework for Sequential Stitching of Confocal Laser Endomicroscopy Images. [[PUB](https://doi.org/10.1007/978-3-032-38470-6_36)] [**`medi.`**] [**`oth.`**]
- Cross-domain Controllable Generation Enables Zero-shot Fundus Image Analysis. [[PUB](https://doi.org/10.1007/978-3-032-38072-2_11)] [[CODE](https://github.com/kaiwenli325/UniVessel)] [**`medi.`**]
- DreamReg: Belief-Driven World Model for 2D-3D Ultrasound Registration. [[PUB](https://doi.org/10.1007/978-3-032-38186-6_4)] [**`medi.`**] [**`pc.`**] [**`dep.`**]
- Dual-Registration Reciprocal Super-Resolution for Prior-Guided Real-Time 4D-MRI. [[PUB](https://doi.org/10.1007/978-3-032-38179-8_13)] [**`medi.`**]
- Efficient Conformal Volumetry for Template-Based Segmentation. [[PUB](https://doi.org/10.1007/978-3-032-38085-2_17)] [[CODE](https://github.com/matthewyccheung/convolt)] [**`medi.`**] [**`dep.`**] [**`oth.`**]
- End2Reg: Learning Task-Specific Segmentation for Markerless Registration in Spine Surgery. [[PUB](https://doi.org/10.1007/978-3-032-38186-6_7)] [**`medi.`**] [**`pc.`**] [**`dep.`**]
- FlowReg: Reconstruction-Guided Flow Matching for Universal Spinal CT/X-Ray Registration. [[PUB](https://doi.org/10.1007/978-3-032-38186-6_8)] [**`medi.`**]
- FSE-Reg: Enhancing 3D Deformable Registration with Frozen Large-Scale Pre-trained Segmentation Encoders. [[PUB](https://doi.org/10.1007/978-3-032-38186-6_9)] [**`medi.`**] [**`dep.`**]
- Human-AI Collaboration for 2D/3D Registration Quality Assurance. [[PUB](https://doi.org/10.1007/978-3-032-38186-6_11)] [**`medi.`**] [**`pc.`**]
- Interpretable Local-to-Global Estimation of Brain Aging Speed From Morphological Changes Using Longitudinal Structural MRI Data. [[PUB](https://doi.org/10.1007/978-3-032-38172-9_31)] [[CODE](https://github.com/Kateridge/MorphologyAgingSpeed)] [**`medi.`**] [**`oth.`**]
- Intraoperative Fluoroscopy-Volume Registration Using Virtual-Supervision Skeleton Attention. [[PUB](https://doi.org/10.1007/978-3-032-38186-6_13)] [**`medi.`**]
- Intraoperative X-Ray-Guided Tumor Tracking via Dynamic 3D/2D Registration with Task-Driven 3D Gaussian Priors. [[PUB](https://doi.org/10.1007/978-3-032-38186-6_14)] [**`medi.`**]
- Joint Decomposition and Learned Deformation for Part-to-Whole MRI to Histology Registration. [[PUB](https://doi.org/10.1007/978-3-032-38186-6_15)] [**`medi.`**] [**`dep.`**]
- Keypoint Correspondence Learning for CBCT-IOS Registration. [[PUB](https://doi.org/10.1007/978-3-032-38186-6_16)] [**`medi.`**]
- KGT-Reg: Knowledge-Guided Multimodal Framework for Medical Image Registration. [[PUB](https://doi.org/10.1007/978-3-032-38186-6_17)] [**`medi.`**]
- KiMoCo-Net: Dual-Domain Learning for MRI Motion Artifact Correction. [[PUB](https://doi.org/10.1007/978-3-032-38179-8_23)] [[CODE](https://github.com/marina513/Prior-Mixer-KiMoCoNet)] [**`medi.`**] [**`dep.`**]
- Latent Lessons from Histopathology: A Registration-Free Cross-Modal Supervision Framework for mpMRI-Based ISUP Grading. [[PUB](https://doi.org/10.1007/978-3-032-38224-5_23)] [**`medi.`**]
- Learning Hierarchical Anatomy-Grounded Representation for Cross-Modal Registration. [[PUB](https://doi.org/10.1007/978-3-032-38186-6_19)] [**`medi.`**]
- Learning Modality-Invariant Structure and Distribution Alignment for Multimodal Medical Image Registration. [[PUB](https://doi.org/10.1007/978-3-032-38186-6_20)] [**`medi.`**]
- Learning Prototypes for Unsupervised Joint Generation of Conditional Templates and Atlases. [[PUB](https://doi.org/10.1007/978-3-032-38186-6_21)] [[CODE](https://github.com/LSYLAB/LatentAtlas)] [**`medi.`**]
- LinGuinE: Longitudinal Guidance Estimation for Volumetric Tumour Segmentation. [[PUB](https://doi.org/10.1007/978-3-032-38082-1_29)] [[CODE](https://github.com/n-e-garibli/LinGuinE)] [**`medi.`**]
- Making HE Histopathological Images More Colorful by Conditional Flow Matching. [[PUB](https://doi.org/10.1007/978-3-032-38224-5_29)] [**`medi.`**]
- Non-linear INR-Based Motion Modeling for 4D Radiotherapy. [[PUB](https://doi.org/10.1007/978-3-032-38236-8_27)] [[CODE](https://github.com/IPMI-ICNS-UKE/INR-Motion-Modeling)] [**`medi.`**] [**`data.`**]
- OPS: One-Shot Point Prompted Semantics-Aware Learning for Medical Image Registration. [[PUB](https://doi.org/10.1007/978-3-032-38186-6_24)] [**`medi.`**]
- Optimal Steps for Fast Diffeomorphic Shape Registration. [[PUB](https://doi.org/10.1007/978-3-032-38186-6_25)] [**`medi.`**]
- PathoMamba: Piecewise-Diffeomorphic Registration via Stiffness-Modulated State Space Dynamics. [[PUB](https://doi.org/10.1007/978-3-032-38186-6_26)] [**`medi.`**]
- Really Need Recursion? Revisiting One-Pass Registration with Multi-Level Multi-Space Contextual Guidance. [[PUB](https://doi.org/10.1007/978-3-032-38186-6_27)] [**`medi.`**]
- SAMoCo: A Learning-Initialized and Physics-Refined Framework for Sampling-Agnostic Motion Correction in MRI. [[PUB](https://doi.org/10.1007/978-3-032-38179-8_47)] [**`medi.`**] [**`data.`**] [**`dep.`**]
- Set-Based Groupwise Registration for Variable-Length, Variable-Contrast Cardiac MRI. [[PUB](https://doi.org/10.1007/978-3-032-38186-6_28)] [**`medi.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Shape-Aware Registration Without Pretraining: CT-Ultrasound Bone Surface Alignment via Instance-Level Shape Completion. [[PUB](https://doi.org/10.1007/978-3-032-38186-6_29)] [**`medi.`**]
- SPEAR: Error-Guided Sparse Refinement for Scalable Deformable Medical Image Registration. [[PUB](https://doi.org/10.1007/978-3-032-38186-6_30)] [**`medi.`**]
- SPHARM-Mamba: Rotation-Invariant Multiscale Modeling for Brain Age Prediction. [[PUB](https://doi.org/10.1007/978-3-032-38239-9_53)] [[CODE](https://github.com/Shape-Lab/SPHARM-Mamba)] [**`medi.`**] [**`pc.`**] [**`dep.`**]
- SwallowReg: SAM-Assisted Deformable Registration with Adaptive Global-Local Features for Cine-MRI Swallowing Function Quantification. [[PUB](https://doi.org/10.1007/978-3-032-38186-6_31)] [**`medi.`**]
- Test-Time Adaptation in Optical Coherence Tomography Using Trajectory-Aligned Time-Independent Flow. [[PUB](https://doi.org/10.1007/978-3-032-38072-2_52)] [[CODE](https://github.com/Veit21/tta-flow)] [**`medi.`**]
- TG-OT: Topology-Guided CCTA-IVUS Registration via Optimal Transport Matching. [[PUB](https://doi.org/10.1007/978-3-032-38186-6_32)] [**`medi.`**] [**`data.`**]
- Uncovering Interpretable Point-Wise Image Correspondences from Deep Segmentation Features. [[PUB](https://doi.org/10.1007/978-3-032-38186-6_35)] [**`medi.`**] [**`pc.`**] [**`dep.`**]
- Validation of simulation-based evaluation by inclusion of unlabeled data and meta-ablation. [[PUB](https://doi.org/10.1007/978-3-032-38072-2_61)] [**`medi.`**] [**`data.`**]
- VarDeFlow: Variational Deformation Learning with Flow Matching for Multi-organ Cross-Modality Medical Image Synthesis. [[PUB](https://doi.org/10.1007/978-3-032-38186-6_36)] [**`medi.`**]
- Vis2Reg: Visibility-Aware Landmark-Free Geometric 3D-2D Registration for Liver Laparoscopy. [[PUB](https://doi.org/10.1007/978-3-032-38186-6_37)] [**`medi.`**] [**`dep.`**] [**`oth.`**]

### JBHI
- Cross-Correlation Rectification for Robust Deformable Registration of Brain Tumor MRI Between Preoperative and Postoperative Phases. [[PUB](https://doi.org/10.1109/JBHI.2025.3648846)] [**`medi.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Cross-Modality Image Registration via Generating Aligned Image Using Reference-Augmented Framework. [[PUB](https://doi.org/10.1109/JBHI.2025.3642431)] [**`medi.`**] [**`data.`**] [**`dep.`**]
- Deformable Medical Image Registration With Effective Anatomical Structure Representation and Divide-and-Conquer Network. [[PUB](https://doi.org/10.1109/JBHI.2025.3639819)] [**`medi.`**] [**`pc.`**] [**`dep.`**] [**`oth.`**]
- Diffusion Tensor Magnetic Resonance Image Registration Based on Parallel Dual-Channel VoxelMorph. [[PUB](https://doi.org/10.1109/JBHI.2025.3644884)] [**`medi.`**] [**`pc.`**] [**`dep.`**] [**`oth.`**]
- GuidedMorph: Two-Stage Deformable Registration for Breast MRI. [[PUB](https://doi.org/10.1109/JBHI.2025.3647349)] [**`medi.`**] [**`pc.`**] [**`data.`**] [**`dep.`**]
- LADDA: Latent Diffusion-Based Domain-Adaptive Feature Disentangling for Unsupervised Multi-Modal Medical Image Registration. [[PUB](https://doi.org/10.1109/JBHI.2025.3588511)] [**`medi.`**] [**`dep.`**]
- Medical Image Privacy in Federated Learning: Segmentation-Reorganization and Sparsified Gradient Matching Attacks. [[PUB](https://doi.org/10.1109/JBHI.2025.3593631)] [**`medi.`**]
- Resolving the Ambiguity of Complete-to-Partial Point Cloud Registration for Image-Guided Liver Surgery With Patches-to-Partial Matching. [[PUB](https://doi.org/10.1109/JBHI.2025.3583875)] [[CODE](https://github.com/zixinyang9109/P2P)]

### ACL
- Beyond the Panorama: Training-Free Hierarchical Perception-Reasoning for Fine-Grained Vision in MLLMs. [[PUB](https://aclanthology.org/2026.acl-long.1409/)] [**`dep.`**] [**`oth.`**]
- JobMatchAI - An Intelligent Job Matching Platform Using Knowledge Graphs, Semantic Search and Explainable AI. [[PUB](https://aclanthology.org/2026.acl-demo.52/)] [**`data.`**] [**`dep.`**]
- PanoramaRAG: Enabling Consistent Global Topic Awareness in Graph-Based RAG. [[PUB](https://aclanthology.org/2026.findings-acl.1998/)] [**`dep.`**] [**`oth.`**]

### AI
- Identifying heterophilic neighbors via confidence-based subgraph matching for graph neural networks. [[PUB](https://doi.org/10.1016/j.artint.2026.104575)] [**`dep.`**] [**`oth.`**]

### EMNLP
- AIM: Anchor Identity Features, Then Match for Multimodal Large Language Model Unlearning. [[PUB](https://aclanthology.org/2026.findings-emnlp.1439/)] [**`dep.`**]
- Building Interpretable Feature Representations for Resume–Vacancy Matching by Distilling Production LLM Signals. [[PUB](https://aclanthology.org/2026.emnlp-industry.71/)] [**`dep.`**]
- MOSAIC: A Large-Scale Multimodal Open-Course Segmentation and Alignment Corpus in Chinese. [[PUB](https://aclanthology.org/2026.findings-emnlp.246/)] [**`data.`**] [**`oth.`**]
- MosaicAudio: Multi-Teacher On-Policy Distillation for Controllable Video-to-Audio Generation. [[PUB](https://aclanthology.org/2026.emnlp-main.1013/)] [**`data.`**] [**`dep.`**]
- TechMatch: Matching Enterprise Technology Demands to Academic Resources with Graph-Augmented Retrieval. [[PUB](https://aclanthology.org/2026.emnlp-demos.59/)] [**`data.`**]
- Weaving Visual Narratives: Agentic Image Bundle Composition Beyond Atomic Visual Matching. [[PUB](https://aclanthology.org/2026.emnlp-main.1488/)] [[CODE](https://github.com/LaVieEnRose365/Image-Bundle-Composition)] [**`data.`**] [**`dep.`**]

### ICDE
- Efficient Graph Matching with Pattern Reduction. [[PUB](https://doi.org/10.1109/ICDE65706.2026.00248)] [**`oth.`**]

### INFOCOM
- Risk-Guided Scheduling for Spatio-Temporal Collaborative Perception in Vehicular Networks. [[PUB](https://doi.org/10.1109/INFOCOM59046.2026.11571711)] [**`pc.`**] [**`data.`**] [**`dep.`**]

### ISCA
- ICP: Exploiting Instruction Correlation for Prefetching Irregular Memory Accesses. [[PUB](https://doi.org/10.1109/ISCA66397.2026.00146)] [**`pc.`**]

### KDD
- BrainNetGFM: A Graph-Based Foundation Model for Brain Network Construction Integrating Individualized Geometry and Joint Self-Supervised Learning. [[PUB](https://doi.org/10.1145/3770855.3818988)] [[CODE](https://github.com/BrainLabA/BrainNetGFM)] [**`medi.`**] [**`pc.`**] [**`data.`**] [**`dep.`**]
- Decoupling and Damping: Structurally-Regularized Gradient Matching for Multimodal Graph Condensation. [[PUB](https://doi.org/10.1145/3770855.3817668)] [[CODE](https://github.com/suni-shen/SR-GM)] [**`data.`**] [**`dep.`**]
- TS-Arena - A Live Forecast Pre-Registration Platform. [[PUB](https://doi.org/10.1145/3770855.3817515)] [**`data.`**] [**`dep.`**]

### SIGIR
- GeoSearch: Augmenting Worldwide Geolocalization with Web-Scale Reverse Image Search and Image Matching. [[PUB](https://doi.org/10.1145/3805712.3809936)] [**`rs.`**] [**`oth.`**]

### S&P
- Scalable Registration-Based Encryption from Lattices. [[PUB](https://doi.org/10.1109/SP63933.2026.00199)]

### WWW
- Text-attributed Graph Condensation via Text Selection and Attribute Matching. [[PUB](https://doi.org/10.1145/3774904.3792205)] [[CODE](https://github.com/SundayVHan/TAGSAM)] [**`dep.`**]

## 2025

### CVPR
- AffordDP: Generalizable Diffusion Policy with Transferable Affordance. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Wu_AffordDP_Generalizable_Diffusion_Policy_with_Transferable_Affordance_CVPR_2025_paper.html)] [**`pc.`**]
- AutoURDF: Unsupervised Robot Modeling from Point Cloud Frames Using Cluster Registration. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Lin_AutoURDF_Unsupervised_Robot_Modeling_from_Point_Cloud_Frames_Using_Cluster_CVPR_2025_paper.html)]
- Blood Flow Speed Estimation with Optical Coherence Tomography Angiography Images. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Cheng_Blood_Flow_Speed_Estimation_with_Optical_Coherence_Tomography_Angiography_Images_CVPR_2025_paper.html)] [[CODE](https://github.com/Spritea/OCTA-Flow)]
- Bridge Frame and Event: Common Spatiotemporal Fusion for High-Dynamic Scene Optical Flow. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Zhou_Bridge_Frame_and_Event_Common_Spatiotemporal_Fusion_for_High-Dynamic_Scene_CVPR_2025_paper.html)] [**`oth.`**]
- CamFreeDiff: Camera-free Image to Panorama Generation with Diffusion Model. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Yuan_CamFreeDiff_Camera-free_Image_to_Panorama_Generation_with_Diffusion_Model_CVPR_2025_paper.html)]
- CARL: A Framework for Equivariant Image Registration. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Greer_CARL_A_Framework_for_Equivariant_Image_Registration_CVPR_2025_paper.html)]
- ColabSfM: Collaborative Structure-from-Motion by Point Cloud Registration. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Edstedt_ColabSfM_Collaborative_Structure-from-Motion_by_Point_Cloud_Registration_CVPR_2025_paper.html)]
- CoMatcher: Multi-View Collaborative Feature Matching. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Zhang_CoMatcher_Multi-View_Collaborative_Feature_Matching_CVPR_2025_paper.html)] [**`data.`**]
- Consistency-aware Self-Training for Iterative-based Stereo Matching. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Zhou_Consistency-aware_Self-Training_for_Iterative-based_Stereo_Matching_CVPR_2025_paper.html)] [**`data.`**] [**`oth.`**]
- Cross-Rejective Open-Set SAR Image Registration. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Mao_Cross-Rejective_Open-Set_SAR_Image_Registration_CVPR_2025_paper.html)]
- DEFOM-Stereo: Depth Foundation Model Based Stereo Matching. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Jiang_DEFOM-Stereo_Depth_Foundation_Model_Based_Stereo_Matching_CVPR_2025_paper.html)] [[CODE](https://github.com/insta360-research-team/defom-stereo)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- DFM: Differentiable Feature Matching for Anomaly Detection. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Wu_DFM_Differentiable_Feature_Matching_for_Anomaly_Detection_CVPR_2025_paper.html)] [**`dep.`**]
- DPFlow: Adaptive Optical Flow Estimation with a Dual-Pyramid Framework. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Morimitsu_DPFlow_Adaptive_Optical_Flow_Estimation_with_a_Dual-Pyramid_Framework_CVPR_2025_paper.html)] [[CODE](https://github.com/hmorimitsu/ptlflow/tree/main/ptlflow/models/dpflow)]
- Dr. Splat: Directly Referring 3D Gaussian Splatting via Direct Language Embedding Registration. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Jun-Seong_Dr._Splat_Directly_Referring_3D_Gaussian_Splatting_via_Direct_Language_CVPR_2025_paper.html)]
- Dual Focus-Attention Transformer for Robust Point Cloud Registration. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Fu_Dual_Focus-Attention_Transformer_for_Robust_Point_Cloud_Registration_CVPR_2025_paper.html)]
- DV-Matcher: Deformation-based Non-rigid Point Cloud Matching Guided by Pre-trained Visual Features. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Chen_DV-Matcher_Deformation-based_Non-rigid_Point_Cloud_Matching_Guided_by_Pre-trained_Visual_CVPR_2025_paper.html)] [[CODE](https://github.com/rqhuang88/DV-Matcher)] [**`pc.`**] [**`dep.`**]
- EDCFlow: Exploring Temporally Dense Difference Maps for Event-based Optical Flow Estimation. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Liu_EDCFlow_Exploring_Temporally_Dense_Difference_Maps_for_Event-based_Optical_Flow_CVPR_2025_paper.html)]
- EDM: Equirectangular Projection-Oriented Dense Kernelized Feature Matching. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Jung_EDM_Equirectangular_Projection-Oriented_Dense_Kernelized_Feature_Matching_CVPR_2025_paper.html)] [**`dep.`**]
- FG^2: Fine-Grained Cross-View Localization by Fine-Grained Feature Matching. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Xia_FG2_Fine-Grained_Cross-View_Localization_by_Fine-Grained_Feature_Matching_CVPR_2025_paper.html)] [[CODE](https://github.com/vita-epfl/FG2)] [**`rs.`**] [**`pc.`**] [**`data.`**] [**`dep.`**]
- FloVD: Optical Flow Meets Video Diffusion Model for Enhanced Camera-Controlled Video Synthesis. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Jin_FloVD_Optical_Flow_Meets_Video_Diffusion_Model_for_Enhanced_Camera-Controlled_CVPR_2025_paper.html)]
- Floxels: Fast Unsupervised Voxel Based Scene Flow Estimation. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Hoffmann_Floxels_Fast_Unsupervised_Voxel_Based_Scene_Flow_Estimation_CVPR_2025_paper.html)] [**`pc.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- FoundationStereo: Zero-Shot Stereo Matching. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Wen_FoundationStereo_Zero-Shot_Stereo_Matching_CVPR_2025_paper.html)] [[CODE](https://github.com/NVlabs/FoundationStereo)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- GraphI2P: Image-to-Point Cloud Registration with Exploring Pattern of Correspondence via Graph Learning. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Bie_GraphI2P_Image-to-Point_Cloud_Registration_with_Exploring_Pattern_of_Correspondence_via_CVPR_2025_paper.html)]
- Gromov-Wasserstein Problem with Cyclic Symmetry. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Takeda_Gromov-Wasserstein_Problem_with_Cyclic_Symmetry_CVPR_2025_paper.html)] [**`pc.`**] [**`oth.`**]
- HeMoRa: Unsupervised Heuristic Consensus Sampling for Robust Point Cloud Registration. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Yan_HeMoRa_Unsupervised_Heuristic_Consensus_Sampling_for_Robust_Point_Cloud_Registration_CVPR_2025_paper.html)]
- ICP: Immediate Compensation Pruning for Mid-to-high Sparsity. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Luo_ICP_Immediate_Compensation_Pruning_for_Mid-to-high_Sparsity_CVPR_2025_paper.html)]
- Image Over Text: Transforming Formula Recognition Evaluation with Character Detection Matching. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Wang_Image_Over_Text_Transforming_Formula_Recognition_Evaluation_with_Character_Detection_CVPR_2025_paper.html)] [[CODE](https://github.com/opendatalab/UniMERNet/tree/main/cdm)]
- Implicit Correspondence Learning for Image-to-Point Cloud Registration. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Li_Implicit_Correspondence_Learning_for_Image-to-Point_Cloud_Registration_CVPR_2025_paper.html)]
- JamMa: Ultra-lightweight Local Feature Matching with Joint Mamba. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Lu_JamMa_Ultra-lightweight_Local_Feature_Matching_with_Joint_Mamba_CVPR_2025_paper.html)] [**`data.`**] [**`dep.`**]
- MINIMA: Modality Invariant Image Matching. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Ren_MINIMA_Modality_Invariant_Image_Matching_CVPR_2025_paper.html)] [[CODE](https://github.com/LSXI7/MINIMA)]
- Mosaic of Modalities: A Comprehensive Benchmark for Multimodal Graph Learning. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Zhu_Mosaic_of_Modalities_A_Comprehensive_Benchmark_for_Multimodal_Graph_Learning_CVPR_2025_paper.html)]
- Mosaic3D: Foundation Dataset and Model for Open-Vocabulary 3D Segmentation. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Lee_Mosaic3D_Foundation_Dataset_and_Model_for_Open-Vocabulary_3D_Segmentation_CVPR_2025_paper.html)]
- Multi-Modal Synergistic Implicit Image Enhancement for Efficient Optical Flow Estimation. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Dai_Multi-Modal_Synergistic_Implicit_Image_Enhancement_for_Efficient_Optical_Flow_Estimation_CVPR_2025_paper.html)] [**`oth.`**]
- MultiMorph: On-demand Atlas Construction. [[PUB](https://arxiv.org/pdf/2504.00247)] [CODE](https://github.com/mabulnaga/multimorph)
- OmniSplat: Taming Feed-Forward 3D Gaussian Splatting for Omnidirectional Images with Editable Capabilities. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Lee_OmniSplat_Taming_Feed-Forward_3D_Gaussian_Splatting_for_Omnidirectional_Images_with_CVPR_2025_paper.html)] [[CODE](https://github.com/esw0116/OmniSplat)] [**`dep.`**] [**`oth.`**]
- Optical-Flow Guided Prompt Optimization for Coherent Video Generation. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Nam_Optical-Flow_Guided_Prompt_Optimization_for_Coherent_Video_Generation_CVPR_2025_paper.html)]
- PanDA: Towards Panoramic Depth Anything with Unlabeled Panoramas and Mobius Spatial Augmentation. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Cao_PanDA_Towards_Panoramic_Depth_Anything_with_Unlabeled_Panoramas_and_Mobius_CVPR_2025_paper.html)] [**`pc.`**] [**`dep.`**] [**`oth.`**]
- Panorama Generation From NFoV Image Done Right. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Zheng_Panorama_Generation_From_NFoV_Image_Done_Right_CVPR_2025_paper.html)]
- PanSplat: 4K Panorama Synthesis with Feed-Forward Gaussian Splatting. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Zhang_PanSplat_4K_Panorama_Synthesis_with_Feed-Forward_Gaussian_Splatting_CVPR_2025_paper.html)] [[CODE](https://github.com/chengzhag/pansplat)] [**`oth.`**]
- Phoenix: A Motion-based Self-Reflection Framework for Fine-grained Robotic Action Correction. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Xia_Phoenix_A_Motion-based_Self-Reflection_Framework_for_Fine-grained_Robotic_Action_Correction_CVPR_2025_paper.html)] [[CODE](https://github.com/GeWu-Lab/Motion-Based-Self-Reflection-Framework)]
- Progressive Correspondence Regenerator for Robust 3D Registration. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Zhao_Progressive_Correspondence_Regenerator_for_Robust_3D_Registration_CVPR_2025_paper.html)]
- RUBIK: A Structured Benchmark for Image Matching across Geometric Challenges. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Loiseau_RUBIK_A_Structured_Benchmark_for_Image_Matching_across_Geometric_Challenges_CVPR_2025_paper.html)]
- SACB-Net: Spatial-awareness Convolutions for Medical Image Registration. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Cheng_SACB-Net_Spatial-awareness_Convolutions_for_Medical_Image_Registration_CVPR_2025_paper.html)] [CODE](https://github.com/x-xc/SACB_Net)
- SCFlow2: Plug-and-Play Object Pose Refiner with Shape-Constraint Scene Flow. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Wang_SCFlow2_Plug-and-Play_Object_Pose_Refiner_with_Shape-Constraint_Scene_Flow_CVPR_2025_paper.html)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Shape and Texture: What Influences Reliable Optical Flow Estimation?. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Long_Shape_and_Texture_What_Influences_Reliable_Optical_Flow_Estimation_CVPR_2025_paper.html)] [[CODE](https://github.com/llesky/Robustness-Analysis-Optical-Flow)] [**`oth.`**]
- Stable-SCore: A Stable Registration-based Framework for 3D Shape Correspondence. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Liu_Stable-SCore_A_Stable_Registration-based_Framework_for_3D_Shape_Correspondence_CVPR_2025_paper.html)]
- STCOcc: Sparse Spatial-Temporal Cascade Renovation for 3D Occupancy and Scene Flow Prediction. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Liao_STCOcc_Sparse_Spatial-Temporal_Cascade_Renovation_for_3D_Occupancy_and_Scene_CVPR_2025_paper.html)] [[CODE](https://github.com/lzzzzzm/STCOcc)] [**`dep.`**] [**`oth.`**]
- Stereo Anywhere: Robust Zero-Shot Deep Stereo Matching Even Where Either Stereo or Mono Fail. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Bartolomei_Stereo_Anywhere_Robust_Zero-Shot_Deep_Stereo_Matching_Even_Where_Either_CVPR_2025_paper.html)] [[CODE](https://github.com/bartn8/stereoanywhere)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Test-Time Domain Generalization via Universe Learning: A Multi-Graph Matching Approach for Medical Image Segmentation. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Lv_Test-Time_Domain_Generalization_via_Universe_Learning_A_Multi-Graph_Matching_Approach_CVPR_2025_paper.html)] [[CODE](https://github.com/Yore0/TTDG-MGM)]
- Thin-Shell-SfT: Fine-Grained Monocular Non-rigid 3D Surface Tracking with Neural Deformation Fields. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Kairanda_Thin-Shell-SfT_Fine-Grained_Monocular_Non-rigid_3D_Surface_Tracking_with_Neural_Deformation_CVPR_2025_paper.html)]
- Towards Optimizing Large-Scale Multi-Graph Matching in Bioimaging. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Kahl_Towards_Optimizing_Large-Scale_Multi-Graph_Matching_in_Bioimaging_CVPR_2025_paper.html)] [**`oth.`**]
- Towards Realistic Example-based Modeling via 3D Gaussian Stitching. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Gao_Towards_Realistic_Example-based_Modeling_via_3D_Gaussian_Stitching_CVPR_2025_paper.html)]
- Unlocking Generalization Power in LiDAR Point Cloud Registration. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Zeng_Unlocking_Generalization_Power_in_LiDAR_Point_Cloud_Registration_CVPR_2025_paper.html)]
- VoteFlow: Enforcing Local Rigidity in Self-Supervised Scene Flow. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Lin_VoteFlow_Enforcing_Local_Rigidity_in_Self-Supervised_Scene_Flow_CVPR_2025_paper.html)] [[CODE](https://github.com/tudelft-iv/VoteFlow)] [**`pc.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Zero-Shot Monocular Scene Flow Estimation in the Wild. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Liang_Zero-Shot_Monocular_Scene_Flow_Estimation_in_the_Wild_CVPR_2025_paper.html)] [**`oth.`**]
- Zero-shot RGB-D Point Cloud Registration with Pre-trained Large Vision Model. [[PUB](https://openaccess.thecvf.com/content/CVPR2025/html/Jiang_Zero-shot_RGB-D_Point_Cloud_Registration_with_Pre-trained_Large_Vision_Model_CVPR_2025_paper.html)]

### ICCV
- Adversarial Distribution Matching for Diffusion Distillation Towards Efficient Image and Video Synthesis. [[PUB](https://doi.org/10.1109/ICCV51701.2025.01562)]
- Aligning Information Capacity Between Vision and Language via Dense-to-Sparse Feature Distillation for Image-Text Matching. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02013)]
- AM-Adapter: Appearance Matching Adapter for Exemplar-Based Semantic Image Synthesis In-the-Wild. [[PUB](https://doi.org/10.1109/ICCV51701.2025.01586)]
- Anchor Token Matching: Implicit Structure Locking for Training-Free AR Image Editing. [[PUB](https://doi.org/10.1109/ICCV51701.2025.01688)] [[CODE](https://github.com/hutaiHang/ATM)] [**`dep.`**]
- A Plug-and-Play Physical Motion Restoration Approach for In-the-Wild High-Difficulty Motions. [[PUB](https://doi.org/10.1109/ICCV51701.2025.01234)] [**`medi.`**] [**`data.`**]
- Balanced Image Stylization with Style Matching Score. [[PUB](https://doi.org/10.1109/ICCV51701.2025.01611)]
- BANet: Bilateral Aggregation Network for Mobile Stereo Matching. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02681)] [[CODE](https://github.com/gangweix/banet)] [**`data.`**] [**`oth.`**]
- Buffer-X: Towards Zero-Shot Point Cloud Registration in Diverse Scenes. [[PUB](https://doi.org/10.1109/ICCV51701.2025.00367)] [[CODE](https://github.com/MIT-SPARK/BUFFER-X)]
- CABLD: Contrast-Agnostic Brain Landmark Detection with Consistency-Based Regularization. [[PUB](https://doi.org/10.1109/ICCV51701.2025.01951)] [[CODE](https://github.com/HealthX-Lab/CABLD)] [**`medi.`**] [**`dep.`**]
- CA-I2P: Channel-Adaptive Registration Network with Global Optimal Selection. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02575)] [**`pc.`**]
- CasP: Improving Semi-Dense Feature Matching Pipeline Leveraging Cascaded Correspondence Priors for Guidance. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02605)] [[CODE](https://github.com/pq-chen/CasP)] [**`rs.`**] [**`pc.`**] [**`dep.`**]
- CoMatch: Dynamic Covisibility-Aware Transformer for Bilateral Subpixel-Level Semi-Dense Image Matching. [[PUB](https://doi.org/10.1109/ICCV51701.2025.01721)] [[CODE](https://github.com/ZizhuoLi/CoMatch)]
- ConsistentCity: Semantic Flow-guided Occupancy DiT for Temporally Consistent Driving Scene Synthesis. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02448)] [**`data.`**] [**`dep.`**]
- Correspondence-Free Fast and Robust Spherical Point Pattern Registration. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02614)] [[CODE](https://github.com/ARLab-VT/Robust-Vector-Set-Alignment)]
- Diff2I2P: Differentiable Image-to-Point Cloud Registration with Diffusion Prior. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02391)] [[CODE](https://github.com/mujc2021/Diff2I2P)]
- Diving into the Fusion of Monocular Priors for Generalized Stereo Matching. [[PUB](https://doi.org/10.1109/ICCV51701.2025.01381)] [[CODE](https://github.com/YaoChengTang/Diving-into-the-Fusion-of-Monocular-Priors-for-Generalized-Stereo-Matching)] [**`pc.`**] [**`dep.`**] [**`oth.`**]
- DreamCube: RGB-D Panorama Generation via Multi-plane Synchronization. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02311)] [**`pc.`**] [**`dep.`**] [**`oth.`**]
- EDFFDNet: Towards Accurate and Efficient Unsupervised Multi-Grid Image Registration. [[PUB](https://doi.org/10.1109/ICCV51701.2025.00485)]
- EDM: Efficient Deep Feature Matching. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02431)] [[CODE](https://github.com/chicleee/EDM)] [**`dep.`**]
- EMatch: A Unified Framework for Event-Based Optical Flow and Stereo Matching. [[PUB](https://doi.org/10.1109/ICCV51701.2025.00553)] [[CODE](https://github.com/BIT-Vision/EMatch)] [**`oth.`**]
- ERNet: Efficient Non-Rigid Registration Network for Point Sequences. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02521)]
- Fine-Grained 3D Gaussian Head Avatars Modeling from Static Captures Via Joint Reconstruction and Registration. [[PUB](https://doi.org/10.1109/ICCV51701.2025.01326)]
- Flow4Agent: Long-form Video Understanding via Motion Prior from Optical Flow. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02211)]
- FlowSeek: Optical Flow Made Easier with Depth Foundation Models and Motion Bases. [[PUB](https://doi.org/10.1109/ICCV51701.2025.00537)]
- Focal Plane Visual Feature Generation and Matching on a Pixel Processor Array. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02696)] [**`pc.`**]
- GaussianReg: Rapid 2D/3D Registration for Emergency Surgery Via Explicit 3D Modeling with Gaussian Primitives. [[PUB](https://doi.org/10.1109/ICCV51701.2025.01995)]
- GenFlow3D: Generative Scene Flow Estimation and Prediction on Point Cloud Sequences. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02552)] [[CODE](https://github.com/ustc-hlli/GenFlow3D)] [**`pc.`**] [**`dep.`**] [**`oth.`**]
- Global Regulation and Excitation via Attention Tuning for Stereo Matching. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02369)] [[CODE](https://github.com/JarvisLee0423/GREAT-Stereo)] [**`data.`**] [**`oth.`**]
- HOMO-Feature: Cross-Arbitrary-Modal Image Matching with Homomorphism of Organized Major Orientation. [[PUB](https://doi.org/10.1109/ICCV51701.2025.00981)] [**`oth.`**]
- How Do Optical Flow and Textual Prompts Collaborate to Assist in Audio-Visual Semantic Segmentation?. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02167)]
- HyperGCT: A Dynamic Hyper-GNN-Learned Geometric Constraint for 3D Registration. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02295)]
- IM360: Large-scale Indoor Mapping with 360 Cameras. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02697)]
- LBM: Latent Bridge Matching for Fast Image-to-Image Translation. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02701)]
- Learning Dense Feature Matching via Lifting Single 2D Image to 3D Space. [[PUB](https://doi.org/10.1109/ICCV51701.2025.00624)] [[CODE](https://github.com/Sharpiless/L2M)]
- Learning Large Motion Estimation from Intermediate Representations with a High-Resolution Optical Flow Dataset Featuring Long-Range Dynamic Motion. [[PUB](https://doi.org/10.1109/ICCV51701.2025.00583)]
- Learning Robust Stereo Matching in the Wild with Selective Mixture-of-Experts. [[PUB](https://doi.org/10.1109/ICCV51701.2025.01976)] [[CODE](https://github.com/cocowy1/SMoE-Stereo)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Leveraging Local Patch Alignment to Seam-Cutting for Large Parallax Image Stitching. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02531)] [[CODE](https://github.com/tlliao/LPAM_seam-cutting)] [**`oth.`**]
- LLM-Enhanced Action-Aware Multi-Modal Prompt Tuning for Image-Text Matching. [[PUB](https://doi.org/10.1109/ICCV51701.2025.01929)] [[CODE](https://github.com/MengxiaoTian/LAMP)]
- MDP-Omni: Parameter-free Multimodal Depth Prior-based Sampling for Omnidirectional Stereo Matching. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02429)] [**`oth.`**]
- MEMFOF: High-Resolution Training for Memory-Efficient Multi-Frame Optical Flow Estimation. [[PUB](https://doi.org/10.1109/ICCV51701.2025.00767)] [[CODE](https://github.com/msu-video-group/memfof)]
- Mind the Gap: Aligning Vision Foundation Models to Image Feature Matching. [[PUB](https://doi.org/10.1109/ICCV51701.2025.01889)]
- MonoMobility: Zero-Shot 3D Mobility Analysis from Monocular Videos. [[PUB](https://doi.org/10.1109/ICCV51701.2025.00823)] [**`pc.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- MosaicDiff: Training-free Structural Pruning for Diffusion Model Acceleration Reflecting Pretraining Dynamics. [[PUB](https://doi.org/10.1109/ICCV51701.2025.00162)] [[CODE](https://github.com/bwguo105/MosaicDiff.git)] [**`dep.`**]
- MOSAIC: Generating Consistent, Privacy-Preserving Scenes from Multiple Depth Views in Multi-Room Environments. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02549)] [**`pc.`**] [**`oth.`**]
- PanoLlama: Generating Endless and Coherent Panoramas with Next-Token-Prediction LLMs. [[PUB](https://doi.org/10.1109/ICCV51701.2025.01423)] [[CODE](https://github.com/0606zt/panollama)] [**`data.`**] [**`oth.`**]
- PanoSplatt3R: Leveraging Perspective Pretraining for Generalized Unposed Wide-Baseline Panorama Reconstruction. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02689)] [**`oth.`**]
- PixelStitch: Structure-Preserving Pixel-Wise Bidirectional Warps for Unsupervised Image Stitching. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02611)] [**`oth.`**]
- PriOr-Flow: Enhancing Primitive Panoramic Optical Flow with Orthogonal View. [[PUB](https://doi.org/10.1109/ICCV51701.2025.00506)] [[CODE](https://github.com/longliangLiu/PriOr-Flow)]
- RARE: Refine Any Registration of Pairwise Point Clouds via Zero-Shot Learning. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02464)] [[CODE](https://github.com/zhengcy-lambo/RARE.git)]
- RegGS: Unposed Sparse Views Gaussian Splatting with 3DGS Registration. [[PUB](https://doi.org/10.1109/ICCV51701.2025.00759)]
- Registration beyond Points: General Affine Subspace Alignment via Geodesic Distance on Grassmann Manifold. [[PUB](https://doi.org/10.1109/ICCV51701.2025.00359)] [[CODE](https://github.com/joomeok/GrassmannRegistration)]
- Removing Cost Volumes from Optical Flow Estimators. [[PUB](https://doi.org/10.1109/ICCV51701.2025.00015)] [**`oth.`**]
- ReTracker: Exploring Image Matching for Robust Online Any Point Tracking. [[PUB](https://doi.org/10.1109/ICCV51701.2025.00410)] [**`oth.`**]
- RobuSTereo: Robust Zero-Shot Stereo Matching under Adverse Weather. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02331)] [**`dep.`**] [**`oth.`**]
- S2M2: Scalable Stereo Matching Model for Reliable Depth Estimation. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02481)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- SAC-GNC: SAmple Consensus for adaptive Graduated Non-Convexity. [[PUB](https://doi.org/10.1109/ICCV51701.2025.00547)] [**`pc.`**]
- SGAD: Semantic and Geometric-aware Descriptor for Local Feature Matching. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02515)] [**`data.`**] [**`oth.`**]
- Stereo Any Video: Temporally Consistent Stereo Matching. [[PUB](https://doi.org/10.1109/ICCV51701.2025.01937)] [**`oth.`**]
- TARS: Traffic-Aware Radar Scene Flow Estimation. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02419)] [**`pc.`**] [**`data.`**] [**`oth.`**]
- Top2Pano: Learning to Generate Indoor Panoramas from Top-Down View. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02646)] [**`dep.`**]
- Towards Open-World Generation of Stereo Images and Unsupervised Matching. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02467)] [**`oth.`**]
- TrafficLoc: Localizing Traffic Surveillance Cameras in 3D Scenes. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02664)] [**`pc.`**] [**`data.`**]
- Turboreg: Turboclique for Robust and Efficient Point Cloud Registration. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02447)]
- U-ViLAR: Uncertainty-Aware Visual Localization for Autonomous Driving via Differentiable Association and Registration. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02308)] [**`rs.`**]
- Unsupervised Joint Learning of Optical Flow and Intensity with Event Cameras. [[PUB](https://doi.org/10.1109/ICCV51701.2025.00748)] [[CODE](https://github.com/tub-rip/E2FAI)]
- Unsupervised Rgb-D Point Cloud Registration for Scenes With Low Overlap and Photometric Inconsistency. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02306)] [**`pc.`**]
- V2M4: 4D Mesh Animation Reconstruction from a Single Monocular Video. [[PUB](https://doi.org/10.1109/ICCV51701.2025.01083)] [**`pc.`**]
- What Makes for Text to 360-degree Panorama Generation with Stable Diffusion?. [[PUB](https://doi.org/10.1109/ICCV51701.2025.01537)] [**`dep.`**] [**`oth.`**]
- ZeroStereo: Zero-Shot Stereo Matching from Single Images. [[PUB](https://doi.org/10.1109/ICCV51701.2025.02616)] [[CODE](https://github.com/Windsrain/ZeroStereo)]

### NeurIPS
- A Few Moments Please: Scalable Graphon Learning via Moment Matching. [[PUB](https://papers.nips.cc/paper_files/paper/2025/hash/02304777276646a8ae7aebaf7a56e6b0-Abstract-Conference.html)] [**`data.`**]
- Deep Gaussian from Motion: Exploring 3D Geometric Foundation Models for Gaussian Splatting. [[PUB](https://papers.nips.cc/paper_files/paper/2025/hash/1c2b1c8f7d317719a9ce32dd7386ba35-Abstract-Conference.html)] [[CODE](https://github.com/AIBluefisher/DeepGfM)] [**`nat.`**] [**`dep.`**]
- DeltaFlow: An Efficient Multi-frame Scene Flow Estimation Method. [[PUB](https://papers.nips.cc/paper_files/paper/2025/hash/80613b043d43ffaae9824ee9d4b291e5-Abstract-Conference.html)] [[CODE](https://github.com/Kin-Zhang/DeltaFlow)] [**`oth.`**]
- Depth-Supervised Fusion Network for Seamless-Free Image Stitching. [[PUB](http://papers.nips.cc/paper_files/paper/2025/hash/bcf5b917751e92c941d03512ae75dd03-Abstract-Conference.html)] [**`oth.`**]
- E-MoFlow: Learning Egomotion and Optical Flow from Event Data via Implicit Regularization. [[PUB](http://papers.nips.cc/paper_files/paper/2025/hash/2b7539f0892fdb0e096a2b718c6890f9-Abstract-Conference.html)] [**`oth.`**]
- GeGS-PCR: Fast and Robust Color 3D Point Cloud Registration with Two-Stage Geometric-3DGS Fusion. [[PUB](http://papers.nips.cc/paper_files/paper/2025/hash/0d2e544c1baa964a0e274e711ecdacf5-Abstract-Conference.html)] [**`pc.`**]
- HAIF-GS: Hierarchical and Induced Flow-Guided Gaussian Splatting for Dynamic Scene. [[PUB](https://papers.nips.cc/paper_files/paper/2025/hash/b690b88de1cd9694e356b021bc643ba1-Abstract-Conference.html)] [[CODE](https://github.com/EchoPickle/HAIF-GS)] [**`data.`**] [**`dep.`**]
- ICPC-Eval: Probing the Frontiers of LLM Reasoning with Competitive Programming Contests. [[PUB](http://papers.nips.cc/paper_files/paper/2025/hash/fbcd803d44439b49fc76b250208d8e1f-Abstract-Datasets_and_Benchmarks_Track.html)] [**`dep.`**]
- Image Stitching in Adverse Condition: A Bidirectional-Consistency Learning Framework and Benchmark. [[PUB](http://papers.nips.cc/paper_files/paper/2025/hash/3c963fce0837a28100cf33eba74cda32-Abstract-Conference.html)] [**`data.`**] [**`oth.`**]
- Implicit-ARAP: Efficient Handle-Guided Neural Field Deformation via Local Patch Meshing. [[PUB](http://papers.nips.cc/paper_files/paper/2025/hash/b4c5bb69e44575cb70c8245b6e816b78-Abstract-Conference.html)]
- Injecting Frame-Event Complementary Fusion into Diffusion for Optical Flow in Challenging Scenes. [[PUB](http://papers.nips.cc/paper_files/paper/2025/hash/2d7b46ab7623124c2705683dea36fbef-Abstract-Conference.html)] [**`oth.`**]
- Learning normalized image densities via dual score matching. [[PUB](http://papers.nips.cc/paper_files/paper/2025/hash/818049bb753acade30abd1a6555cc04d-Abstract-Conference.html)]
- Learning Temporal 3D Semantic Scene Completion via Optical Flow Guidance. [[PUB](http://papers.nips.cc/paper_files/paper/2025/hash/08c6112ac1712333f2c319f234b45b12-Abstract-Conference.html)] [**`oth.`**]
- PANORAMA: A Dataset and Benchmarks Capturing Decision Trails and Rationales in Patent Examination. [[PUB](https://papers.nips.cc/paper_files/paper/2025/hash/4aab82c8d6b77c0b6b010145c1bfcdd3-Abstract-Datasets_and_Benchmarks_Track.html)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- PointTruss: K-Truss for Point Cloud Registration. [[PUB](http://papers.nips.cc/paper_files/paper/2025/hash/49ea0f02a4e7da79bc121e29337389ac-Abstract-Conference.html)] [**`pc.`**]
- PolyPose: Deformable 2D/3D Registration via Polyrigid Transformations. [[PUB](http://papers.nips.cc/paper_files/paper/2025/hash/5750f91d8fb9d5c02bd8ad2c3b44456b-Abstract-Conference.html)] [**`pc.`**]
- PPMStereo: Pick-and-Play Memory Construction for Consistent Dynamic Stereo Matching. [[PUB](https://papers.nips.cc/paper_files/paper/2025/hash/8b2fc235787852ead92da2268cd9e90c-Abstract-Conference.html)] [[CODE](https://github.com/cocowy1/PPMStereo)] [**`oth.`**]
- Rectified Point Flow: Generic Point Cloud Pose Estimation. [[PUB](https://papers.nips.cc/paper_files/paper/2025/hash/f72599679c20c6e59878c075706132f1-Abstract-Conference.html)] [[CODE](https://github.com/GradientSpaces/Rectified-Point-Flow)] [**`pc.`**]
- Registration is a Powerful Rotation-Invariance Learner for 3D Anomaly Detection. [[PUB](http://papers.nips.cc/paper_files/paper/2025/hash/07bc722f08f096e6ea7ee99349ff0a86-Abstract-Conference.html)]
- SAM2Flow: Interactive Optical Flow Estimation with Dual Memory for in vivo Microcirculation Analysis. [[PUB](http://papers.nips.cc/paper_files/paper/2025/hash/2d5e30cc59c46aebe9d35a73ff41d32b-Abstract-Conference.html)] [**`oth.`**]
- Stitch and Tell: A Structured Data Augmentation Method for Spatial Understanding. [[PUB](https://papers.nips.cc/paper_files/paper/2025/hash/3173c427cb4ed2d5eaab029c17f221ae-Abstract-Conference.html)] [**`oth.`**]
- Taming generative video models for zero-shot optical flow extraction. [[PUB](http://papers.nips.cc/paper_files/paper/2025/hash/bcc97a47e54a9bec240cf5e5aadfd8fb-Abstract-Conference.html)] [**`oth.`**]
- Towards Unsupervised Training of Matching-based Graph Edit Distance Solver via Preference-aware GAN. [[PUB](https://papers.nips.cc/paper_files/paper/2025/hash/ebf8764ecf0688cdd9fe1e5a9c525d0d-Abstract-Conference.html)] [[CODE](https://github.com/piupiupiuu/GEDRanker)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Unsupervised Trajectory Optimization for 3D Registration in Serial Section Electron Microscopy using Neural ODEs. [[PUB](http://papers.nips.cc/paper_files/paper/2025/hash/b9ecf4d84999a61783c360c3782e801e-Abstract-Conference.html)] [**`medi.`**] [**`pc.`**]

### ICML
- DeFoG: Discrete Flow Matching for Graph Generation. [[PUB](https://proceedings.mlr.press/v267/qin25d.html)] [[CODE](https://github.com/manuelmlmadeira/DeFoG)] [**`dep.`**]
- FlowAR: Scale-wise Autoregressive Image Generation Meets Flow Matching. [[PUB](https://proceedings.mlr.press/v267/ren25e.html)] [[CODE](https://github.com/OliverRensu/FlowAR)]
- FlowDrag: 3D-aware Drag-based Image Editing with Mesh-guided Deformation Vector Flow Fields. [[PUB](https://proceedings.mlr.press/v267/koo25a.html)]
- Functional Alignment Can Mislead: Examining Model Stitching. [[PUB](https://proceedings.mlr.press/v267/smith25a.html)] [[CODE](https://github.com/DHLSmith/stitching)] [**`oth.`**]
- Generative Point Cloud Registration. [[PUB](https://proceedings.mlr.press/v267/jiang25k.html)] [**`pc.`**]
- Graph-Assisted Stitching for Offline Hierarchical Reinforcement Learning. [[PUB](https://proceedings.mlr.press/v267/baek25a.html)] [[CODE](https://github.com/qortmdgh4141/GAS)]
- Neural Graph Matching Improves Retrieval Augmented Generation in Molecular Machine Learning. [[PUB](https://proceedings.mlr.press/v267/wang25dg.html)] [[CODE](https://github.com/coleygroup/ms-pred)] [**`dep.`**] [**`oth.`**]
- Scalable Generation of Spatial Transcriptomics from Histology Images via Whole-Slide Flow Matching. [[PUB](https://proceedings.mlr.press/v267/huang25t.html)]
- TeLoGraF: Temporal Logic Planning via Graph-encoded Flow Matching. [[PUB](https://proceedings.mlr.press/v267/meng25b.html)] [[CODE](https://github.com/mengyuest/telograf)] [**`data.`**] [**`dep.`**]

### ICLR
- Charting the Design Space of Neural Graph Representations for Subgraph Matching. [[PUB](https://openreview.net/pdf?id=5pd78GmXC6)] [[CODE](https://github.com/structlearning/neural-subm-design-space)] [**`oth.`**]
- CubeDiff: Repurposing Diffusion-Based Image Models for Panorama Generation. [[PUB](https://openreview.net/forum?id=M2SsqpxGtc)]
- Discovering Clone Negatives via Adaptive Contrastive Learning for Image-Text Matching. [[PUB](https://openreview.net/forum?id=My9MBsO41H)]
- Discrete Diffusion Schrödinger Bridge Matching for Graph Transformation. [[PUB](https://openreview.net/pdf?id=tQyh0gnfqW)] [[CODE](https://github.com/junhkim1226/DDSBM)]
- Distilled Decoding 1: One-step Sampling of Image Auto-regressive Models with Flow Matching. [[PUB](https://openreview.net/forum?id=zKlFXV87Pp)] [[CODE](https://github.com/imagination-research/Distilled-Decoding-2)]
- Evidential Learning-based Certainty Estimation for Robust Dense Feature Matching. [[PUB](https://openreview.net/pdf?id=4NWtrQciRH)] [**`dep.`**]
- Hierarchical Uncertainty Estimation for Learning-based Registration in Neuroimaging. [[PUB](https://openreview.net/forum?id=w8LMtFY97b)]
- Implicit Neural Surface Deformation with Explicit Velocity Fields. [[PUB](https://openreview.net/forum?id=sYAFiHP6qr)] [**`pc.`**]
- InstaRevive: One-Step Image Enhancement via Dynamic Score Matching. [[PUB](https://openreview.net/forum?id=G1CN7R5qwE)] [[CODE](https://github.com/EternalEvan/InstaRevive)] [**`dep.`**]
- Learning General-purpose Biomedical Volume Representations using Randomized Synthesis. [[PUB](https://arxiv.org/abs/2411.02372)] [CODE](https://github.com/neel-dey/anatomix)
- Learning Partial Graph Matching via Optimal Partial Transport. [[PUB](https://openreview.net/pdf?id=uDXFOurrHM)] [**`dep.`**] [**`oth.`**]
- Learning Structured Universe Graph with Outlier OOD Detection for Partial Matching. [[PUB](https://openreview.net/pdf?id=dmjQLHufev)] [**`dep.`**] [**`oth.`**]
- Linear Spherical Sliced Optimal Transport: A Fast Metric for Comparing Spherical Data. [[PUB](https://openreview.net/pdf?id=fgUFZAxywx)] [**`pc.`**]
- Matcha: Mitigating Graph Structure Shifts with Test-Time Adaptation. [[PUB](https://openreview.net/pdf?id=EpgoFFUM2q)] [[CODE](https://github.com/baowenxuan/Matcha)] [**`dep.`**]
- Mechanistic Permutability: Match Features Across Layers. [[PUB](https://openreview.net/pdf?id=MDvecs7EvO)] [**`data.`**] [**`dep.`**]
- Moner: Motion Correction in Undersampled Radial MRI with Unsupervised Neural Representation. [[PUB](https://openreview.net/forum?id=OdnqG1fYpo)] [[CODE](https://github.com/iwuqing/Moner)]
- Neural Eulerian Scene Flow Fields. [[PUB](https://openreview.net/pdf?id=0CieWy9ONY)] [**`data.`**] [**`oth.`**]
- Non-Adversarial Inverse Reinforcement Learning via Successor Feature Matching. [[PUB](https://openreview.net/pdf?id=LvRQgsvd5V)] [[CODE](https://github.com/arnavkj1995/sfm)] [**`dep.`**]
- Occlusion-aware Non-Rigid Point Cloud Registration via Unsupervised Neural Deformation Correntropy. [[PUB](https://openreview.net/forum?id=cjJqU40nYS)]
- PnP-Flow: Plug-and-Play Image Restoration with Flow Matching. [[PUB](https://openreview.net/forum?id=5AtHrq3B5R)] [[CODE](https://github.com/imigraz/Restora-Flow)]
- T-Stitch: Accelerating Sampling in Pre-Trained Diffusion Models with Trajectory Stitching. [[PUB](https://openreview.net/pdf?id=2mqb8bPHeb)] [[CODE](https://github.com/NVlabs/T-Stitch)] [**`dep.`**] [**`oth.`**]

### AAAI
- A Gaussian Filter-Based 3D Registration Method for Series Section Electron Microscopy. [[PUB](https://doi.org/10.1609/aaai.v39i1.32103)]
- Achieving Ensemble-Like Performance in a Single Model: A Feature Diversification Framework for Image-Text Matching. [[PUB](https://doi.org/10.1609/aaai.v39i10.33182)] [**`dep.`**]
- All-in-One: Transferring Vision Foundation Models into Stereo Matching. [[PUB](https://doi.org/10.1609/aaai.v39i10.33173)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Bridge 2D-3D: Uncertainty-aware Hierarchical Registration Network with Domain Alignment. [[PUB](https://doi.org/10.1609/aaai.v39i3.32251)] [**`pc.`**]
- Cross-PCR: A Robust Cross-Source Point Cloud Registration Framework. [[PUB](https://doi.org/10.1609/aaai.v39i10.33129)]
- DualNet: Robust Self-Supervised Stereo Matching with Pseudo-Label Supervision. [[PUB](https://doi.org/10.1609/aaai.v39i8.32882)] [**`dep.`**] [**`oth.`**]
- Expanding the Scope of Negatives: Boosting Image-Text Matching with Negatives Distribution Guided Learning. [[PUB](https://doi.org/10.1609/aaai.v39i10.33183)]
- FAMNet: Frequency-aware Matching Network for Cross-domain Few-shot Medical Image Segmentation. [[PUB](https://doi.org/10.1609/aaai.v39i2.32184)] [**`medi.`**]
- FlowMamba: Learning Point Cloud Scene Flow with Global Motion Propagation. [[PUB](https://doi.org/10.1609/aaai.v39i5.32560)] [**`pc.`**] [**`dep.`**] [**`oth.`**]
- GRICP: Granular-Ball Iterative Closest Point with Multikernel Correntropy for Point Cloud Fine Registration. [[PUB](https://doi.org/10.1609/aaai.v39i2.32164)]
- HomoMatcher: Achieving Dense Feature Matching with Semi-Dense Efficiency by Homography Estimation. [[PUB](https://doi.org/10.1609/aaai.v39i8.32857)] [**`pc.`**] [**`oth.`**]
- HybridReg: Robust 3D Point Cloud Registration with Hybrid Motions. [[PUB](https://doi.org/10.1609/aaai.v39i3.32284)]
- M2Flow: A Motion Information Fusion Framework for Enhanced Unsupervised Optical Flow Estimation in Autonomous Driving. [[PUB](https://doi.org/10.1609/aaai.v39i7.32767)]
- MASS: Overcoming Language Bias in Image-Text Matching. [[PUB](https://doi.org/10.1609/aaai.v39i3.32262)]
- Matching While Perceiving: Enhance Image Feature Matching with Applicable Semantic Amalgamation. [[PUB](https://doi.org/10.1609/aaai.v39i10.33095)]
- OAMaskFlow: Occlusion-Aware Motion Mask for Scene Flow. [[PUB](https://doi.org/10.1609/aaai.v39i6.32696)] [**`pc.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Object-level Geometric Structure Preserving for Natural Image Stitching. [[PUB](https://doi.org/10.1609/aaai.v39i2.32188)]
- Partial Point Cloud Registration with Multi-view 2D Image Learning. [[PUB](https://doi.org/10.1609/aaai.v39i10.33121)]
- PSReg: Prior-guided Sparse Mixture of Experts for Point Cloud Registration. [[PUB](https://doi.org/10.1609/aaai.v39i4.32395)]
- SemStereo: Semantic-Constrained Stereo Matching Network for Remote Sensing. [[PUB](https://doi.org/10.1609/aaai.v39i15.33730)] [**`rs.`**] [**`pc.`**] [**`oth.`**]
- Stitch, Contrast, and Segment: Learning a Human Action Segmentation Model Using Trimmed Skeleton Videos. [[PUB](https://doi.org/10.1609/aaai.v39i7.32792)]
- Structure Balance and Gradient Matching-Based Signed Graph Condensation. [[PUB](https://doi.org/10.1609/aaai.v39i11.33320)] [[CODE](https://github.com/BaoFit/SGSGC)] [**`dep.`**]
- SVRMamba: Slice-to-Volume Reconstruction from Multiple MRI Stacks with Slice Sequence Guided Mamba. [[PUB](https://doi.org/10.1609/aaai.v39i8.32907)] [**`medi.`**] [**`pc.`**] [**`data.`**] [**`dep.`**]
- Where Precision Meets Efficiency: Transformation Diffusion Model for Point Cloud Registration. [[PUB](https://doi.org/10.1609/aaai.v39i9.33055)]

### IJCAI
- Boosting Zero-shot Stereo Matching Using Large-Scale Mixed Images Sources in the Real World. [[PUB](https://doi.org/10.24963/ijcai.2025/226)]
- GPI-Net: Gestalt-Guided Parallel Interaction Network via Orthogonal Geometric Consistency for Robust Point Cloud Registration. [[PUB](https://doi.org/10.24963/ijcai.2025/118)] [[CODE](https://github.com/XXX/GPI-Net)]
- Leveraging Pretrained Diffusion Models for Zero-Shot Part Assembly. [[PUB](https://doi.org/10.24963/ijcai.2025/264)] [[CODE](https://github.com/Ruiyuan-Zhang/Zero-Shot-Assembly)] [**`pc.`**] [**`dep.`**]
- Multimodal Image Matching Based on Cross-Modality Completion Pre-training. [[PUB](https://doi.org/10.24963/ijcai.2025/246)]
- Optical Flow Estimation for Tiny Objects: New Problem, Specialized Benchmark, and Bioinspired Scheme. [[PUB](https://doi.org/10.24963/ijcai.2025/136)] [[CODE](https://github.com/JaneEliot/OTHR)]
- Top-I2P: Explore Open-Domain Image-to-Point Cloud Registration Using Topology Relationship. [[PUB](https://doi.org/10.24963/ijcai.2025/76)]

### TPAMI
- Adverse Weather Optical Flow: Cumulative Homogeneous-Heterogeneous Adaptation. [[PUB](https://doi.org/10.1109/TPAMI.2024.3466241)]
- Deep Loss Convexification for Learning Iterative Models. [[PUB](https://doi.org/10.1109/TPAMI.2024.3509860)] [**`pc.`**] [**`data.`**] [**`dep.`**]
- Event-Enhanced Snapshot Mosaic Hyperspectral Frame Deblurring. [[PUB](https://doi.org/10.1109/TPAMI.2024.3465455)] [**`rs.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Flow-Anything: Learning Real-World Optical Flow Estimation From Large-Scale Single-View Images. [[PUB](https://doi.org/10.1109/TPAMI.2025.3576851)]
- HandRT: Simultaneous Hand Shape and Appearance Reconstruction With Pose Tracking From Monocular RGB-D Video. [[PUB](https://doi.org/10.1109/TPAMI.2025.3555117)] [**`pc.`**]
- Homeomorphism Prior for False Positive and Negative Problem in Medical Image Dense Contrastive Representation Learning. [[PUB](https://www.arxiv.org/abs/2502.05282)] [CODE](https://github.com/YutingHe-list/GEMINI)
- IGEV++: Iterative Multi-Range Geometry Encoding Volumes for Stereo Matching. [[PUB](https://doi.org/10.1109/TPAMI.2025.3569218)] [[CODE](https://github.com/gangweix/igev)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Investigating Synthetic-to-Real Transfer Robustness for Stereo Matching and Optical Flow Estimation. [[PUB](https://doi.org/10.1109/TPAMI.2025.3584847)]
- MOL: Joint Estimation of Micro-Expression, Optical Flow, and Landmark via Transformer-Graph-Style Convolution. [[PUB](https://doi.org/10.1109/TPAMI.2025.3581162)]
- Non-Rigid Point Cloud Registration via Anisotropic Hybrid Field Harmonization. [[PUB](https://doi.org/10.1109/TPAMI.2025.3572584)]
- RKHS-BA: A Robust Correspondence-Free Multi-View Bundle Adjustment Framework for Semantic Point Clouds. [[PUB](https://doi.org/10.1109/TPAMI.2025.3593521)] [**`pc.`**]
- SceneTracker: Long-Term Scene Flow Estimation Network. [[PUB](https://doi.org/10.1109/TPAMI.2025.3572489)] [[CODE](https://github.com/wwsource/scenetracker)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Self-Supervised High-Order Information Bottleneck Learning of Spiking Neural Network for Robust Event-Based Optical Flow Estimation. [[PUB](https://doi.org/10.1109/TPAMI.2024.3510627)]
- SPARE: Symmetrized Point-to-Plane Distance for Robust Non-Rigid 3D Registration. [[PUB](https://doi.org/10.1109/TPAMI.2025.3598630)] [**`pc.`**]
- StabStitch++: Unsupervised Online Video Stitching With Spatiotemporal Bidirectional Warps. [[PUB](https://doi.org/10.1109/TPAMI.2025.3568829)]
- Unpaired Image-Text Matching via Multimodal Aligned Conceptual Knowledge. [[PUB](https://doi.org/10.1109/TPAMI.2024.3432552)]

### IJCV
- A Physics-Informed Deep Learning Deformable Medical Image Registration Method Based on Neural ODEs. [[PUB](https://doi.org/10.1007/s11263-025-02476-6)]
- A Survey on Deep Stereo Matching in the Twenties. [[PUB](https://doi.org/10.1007/s11263-024-02331-0)] [[CODE](https://github.com/fabiotosi92/awesome-deep-stereo-matching)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Bi-VLGM: Bi-Level Class-Severity-Aware Vision-Language Graph Matching for Text Guided Medical Image Segmentation. [[PUB](https://doi.org/10.1007/s11263-024-02246-w)]
- C2RF: Bridging Multi-modal Image Registration and Fusion via Commonality Mining and Contrastive Learning. [[PUB](https://doi.org/10.1007/s11263-025-02427-1)]
- CEDFlow++: Latent Contour Enhancement for Dark Optical Flow Estimation. [[PUB](https://doi.org/10.1007/s11263-025-02528-x)] [**`oth.`**]
- CLIMS++: Cross Language Image Matching with Automatic Context Discovery for Weakly Supervised Semantic Segmentation. [[PUB](https://doi.org/10.1007/s11263-025-02442-2)] [**`oth.`**]
- Collective Migration-Inspired Large-Deformation Compensation for Nonrigid Image Registration. [[PUB](https://doi.org/10.1007/s11263-025-02538-9)]
- DiffuVolume: Diffusion Model for Volume based Stereo Matching. [[PUB](https://doi.org/10.1007/s11263-025-02362-1)] [**`dep.`**] [**`oth.`**]
- Enhance Image-to-Point-Cloud Registration with Beltrami Flow. [[PUB](https://doi.org/10.1007/s11263-025-02575-4)]
- Feature Matching via Graph Clustering with Local Affine Consensus. [[PUB](https://doi.org/10.1007/s11263-024-02291-5)] [[CODE](https://github.com/YifanLu2000/GCLAC)] [**`oth.`**]
- FlowSDF: Flow Matching for Medical Image Segmentation Using Distance Transforms. [[PUB](https://doi.org/10.1007/s11263-025-02373-y)] [**`medi.`**]
- Generalized Closed-Form Formulae for Feature-Based Subpixel Alignment in Patch-Based Matching. [[PUB](https://doi.org/10.1007/s11263-025-02457-9)] [[CODE](https://github.com/french-paragon/libstevi)] [**`data.`**] [**`oth.`**]
- MosaicFusion: Diffusion Models as Data Augmenters for Large Vocabulary Instance Segmentation. [[PUB](https://doi.org/10.1007/s11263-024-02223-3)] [[CODE](https://github.com/Jiahao000/MosaicFusion)] [**`data.`**] [**`dep.`**]

### TMI
- A Novel Few-Shot Learning Framework for Supervised Diffeomorphic Image Registration Network. [[PUB](https://doi.org/10.1109/TMI.2025.3585199)] [[CODE](https://github.com/weijunping111/RDG-TMI.git)]
- CGNet: A Correlation-Guided Registration Network for Unsupervised Deformable Image Registration. [[PUB](https://doi.org/10.1109/TMI.2024.3505853)]
- ConvexAdam: Self-Configuring Dual-Optimization-Based 3D Multitask Medical Image Registration. [[PUB](https://doi.org/10.1109/TMI.2024.3462248)] [[CODE](http://github.com/multimodallearning/convexAdam)]
- Decoder-Only Image Registration. [[PUB](https://doi.org/10.1109/TMI.2025.3562056)] [[CODE](https://github.com/xi-jia/LessNet)]
- DINO-Reg: Efficient Multimodal Image Registration With Distilled Features. [[PUB](https://doi.org/10.1109/TMI.2025.3567247)] [[CODE](https://github.com/RPIDIAL/DINO-Reg)]
- Estimation of Stiffness Maps in Deforming Cells Through Optical Flow With Bounded Curvature. [[PUB](https://doi.org/10.1109/TMI.2024.3494050)]
- Feedback Attention to Enhance Unsupervised Deep Learning Image Registration in 3D Echocardiography. [[PUB](https://doi.org/10.1109/TMI.2025.3530501)] [[CODE](https://github.com/kamruleee51/Feedback_DLIR)]
- Freehand Ultrafast Doppler Ultrasound Imaging With Optical Tracking Allows for Detailed 3D Reconstruction of Blood Flow in the Human Brain. [[PUB](https://doi.org/10.1109/TMI.2025.3559576)]
- GVM-Net: A GNN-Based Vessel Matching Network for 2D/3D Non-Rigid Coronary Artery Registration. [[PUB](https://doi.org/10.1109/TMI.2025.3540906)]
- Joint Shape Reconstruction and Registration via a Shared Hybrid Diffeomorphic Flow. [[PUB](https://doi.org/10.1109/TMI.2025.3585560)]
- Landmark-Free Preoperative-to-Intraoperative Registration in Laparoscopic Liver Resection. [[PUB](https://doi.org/10.1109/TMI.2025.3574198)] [[CODE](https://github.com/junzastar/Self-P2IR)]
- Morphology-Based Non-Rigid Registration of Coronary Computed Tomography and Intravascular Images Through Virtual Catheter Path Optimization. [[PUB](https://doi.org/10.1109/TMI.2024.3474053)]
- MRI Motion Correction Through Disentangled CycleGAN Based on Multi-Mask K-Space Subsampling. [[PUB](https://doi.org/10.1109/TMI.2024.3523949)]
- Optical Flow-Enhanced Mamba U-Net for Cardiac Phase Detection in Ultrasound Videos. [[PUB](https://doi.org/10.1109/TMI.2025.3550731)]
- OTMorph: Unsupervised Multi-Domain Abdominal Medical Image Registration Using Neural Optimal Transport. [[PUB](https://doi.org/10.1109/TMI.2024.3437295)] [[CODE](https://github.com/boahK/OTMorph)]
- Point Cloud Registration in Laparoscopic Liver Surgery Using Keypoint Correspondence Registration Network. [[PUB](https://doi.org/10.1109/TMI.2024.3457228)]
- Reliable 2D-3D Registration in Dynamic Stereo-Radiography With Energy Barrier Constraints. [[PUB](https://doi.org/10.1109/TMI.2024.3522200)]
- SISMIK for Brain MRI: Deep-Learning-Based Motion Estimation and Model-Based Motion Correction in k-Space. [[PUB](https://doi.org/10.1109/TMI.2024.3446450)]
- SPHARM-Reg: Unsupervised Cortical Surface Registration Using Spherical Harmonics. [[PUB](https://doi.org/10.1109/TMI.2025.3581605)]
- Stitching, Fine-Tuning, and Re-Training: A SAM-Enabled Framework for Semi-Supervised 3D Medical Image Segmentation. [[PUB](https://doi.org/10.1109/TMI.2025.3532084)] [[CODE](https://github.com/ShumengLI/SFR)]
- Streamed Optical Flow Adaptation From Synthetic to Real Dental Scenes. [[PUB](https://doi.org/10.1109/TMI.2025.3573265)] [[CODE](https://github.com/camalab-ai/sofa-flow)]
- Toward Semantically-Consistent Deformable 2D-3D Registration for 3D Craniofacial Structure Estimation From a Single-View Lateral Cephalometric Radiograph. [[PUB](https://doi.org/10.1109/TMI.2024.3456251)] [[CODE](https://github.com/Jyk-122/SC-DREG)]
- Unsupervised Non-Rigid Histological Image Registration Guided by Keypoint Correspondences Based on Learnable Deep Features With Iterative Training. [[PUB](https://doi.org/10.1109/TMI.2024.3447214)]
- UTSRMorph: A Unified Transformer and Superresolution Network for Unsupervised Medical Image Registration. [[PUB](https://doi.org/10.1109/TMI.2024.3467919)] [[CODE](https://github.com/Runshi-Zhang/UTSRMorph)]

### MIA
- A survey on deep learning in medical image registration: New technologies, uncertainty, evaluation metrics, and beyond. [[PUB](https://doi.org/10.1016/j.media.2024.103385)]
- An orchestration learning framework for ultrasound imaging: Prompt-Guided Hyper-Perception and Attention-Matching Downstream Synchronization. [[PUB](https://doi.org/10.1016/j.media.2025.103639)]
- Attention-enhanced Dual-stream Registration Network via Mixed Attention Transformer and Gated Adaptive Fusion. [[PUB](https://doi.org/10.1016/j.media.2025.103713)]
- COLLATOR: Consistent spatial-temporal longitudinal atlas construction via implicit neural representation. [[PUB](https://doi.org/10.1016/j.media.2024.103396)] [[CODE](https://github.com/maopaom/COLLATOR)]
- Deep implicit optimization enables robust learnable features for deformable image registration. [[PUB](https://doi.org/10.1016/j.media.2025.103577)]
- Domain agnostic 2D-3D deformable registration Application to fluoroscopic guidance without contrast agent. [[PUB](https://doi.org/10.1016/j.media.2025.103688)]
- FPM-R2Net: Fused Photoacoustic and operating Microscopic imaging with cross-modality Representation and Registration Network. [[PUB](https://doi.org/10.1016/j.media.2025.103698)]
- HAGMN-UQ: Hyper association graph matching network with uncertainty quantification for coronary artery semantic labeling. [[PUB](https://doi.org/10.1016/j.media.2024.103374)]
- Joint coil sensitivity and motion correction in parallel MRI with a self-calibrating score-based diffusion model. [[PUB](https://doi.org/10.1016/j.media.2025.103502)] [[CODE](https://github.com/MeijiTian/JSMoCo)]
- Learning homeomorphic image registration via conformal-invariant hyperelastic regularisation. [[PUB](https://doi.org/10.1016/j.media.2025.103712)]
- MBSS-T1: Model-based subject-specific self-supervised motion correction for robust cardiac T1 mapping. [[PUB](https://doi.org/10.1016/j.media.2025.103495)] [[CODE](https://github.com/TechnionComputationalMRILab/MBSS-T1)]
- MUsculo-Skeleton-Aware (MUSA) deep learning for anatomically guided head-and-neck CT deformable registration. [[PUB](https://doi.org/10.1016/j.media.2024.103351)] [[CODE](https://github.com/HengjieLiu/DIR-MUSA)]
- Nested hierarchical group-wise registration with a graph-based subgrouping strategy for efficient template construction. [[PUB](https://doi.org/10.1016/j.media.2025.103624)]
- PViT-AIR: Puzzling vision transformer-based affine image registration for multi histopathology and faxitron images of breast tissue. [[PUB](https://doi.org/10.1016/j.media.2024.103356)]
- Recurrent inference machine for medical image registration. [[PUB](https://doi.org/10.1016/j.media.2025.103748)]
- SynMSE: A multimodal similarity evaluator for complex distribution discrepancy  in unsupervised deformable multimodal medical image registration. [[PUB](https://doi.org/10.1016/j.media.2025.103620)]
- USLR: An open-source tool for unbiased and smooth longitudinal registration of brain MRI. [[PUB](https://doi.org/10.1016/j.media.2025.103662)]

### MICCAI
- 2D/3D Registration of Acetabular Hip Implants Under Perspective Projection and Fully Differentiable Ellipse Fitting. [[PUB](https://doi.org/10.1007/978-3-032-05479-1_1)] [**`medi.`**] [**`pc.`**]
- 3D Acetabular Surface Reconstruction from 2D Pre-operative X-Ray Images Using SRVF Elastic Registration and Deformation Graph. [[PUB](https://doi.org/10.1007/978-3-032-05325-1_1)] [**`medi.`**]
- A Comprehensive Pipeline for Aortic Segmentation and Shape Analysis. [[PUB](https://doi.org/10.1007/978-3-032-17734-6_7)] [**`medi.`**] [**`pc.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Adapting Frozen Mono-modal Backbones for Multi-Modal Registration via Contrast-Agnostic Instance Optimization. [[PUB](https://doi.org/10.1007/978-3-032-25169-5_7)] [**`medi.`**] [**`data.`**] [**`dep.`**]
- Aleatoric Uncertainty Medical Image Segmentation Estimation via Flow Matching. [[PUB](https://doi.org/10.1007/978-3-032-06593-3_13)] [[CODE](https://github.com/huynhspm/Data-Uncertainty)] [**`medi.`**]
- A Novel Streamline-based diffusion MRI Tractography Registration Method with Probabilistic Keypoint Detection. [[PUB](https://doi.org/10.1007/978-3-032-05162-2_3)]
- Are Vision Foundation Models Ready for Out-of-the-Box Medical Image Registration?. [[PUB](https://doi.org/10.1007/978-3-032-05559-0_11)] [**`medi.`**] [**`dep.`**]
- Augmented Reality-Based Guidance with Deformable Registration in Head and Neck Tumor Resection. [[PUB](https://doi.org/10.1007/978-3-032-05114-1_5)] [**`medi.`**]
- Automatic Deep Deformable Registration Using Domain Adaptation and Run-Time Optimisation. [[PUB](https://doi.org/10.1007/978-3-032-05114-1_7)] [**`medi.`**]
- Bayesian Transformers and Higher-Order Graph Matching for Cell Tracking in Serial Tissue Sections. [[PUB](https://doi.org/10.1007/978-3-032-05162-2_9)] [[CODE](https://github.com/NabaviLab/bayesian-transformer-cell-tracking)] [**`medi.`**] [**`pc.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- BCRNet: Enhancing Landmark Detection in Laparoscopic Liver Surgery via Bezier Curve Refinement. [[PUB](https://doi.org/10.1007/978-3-032-05127-1_8)] [[CODE](https://github.com/jinlab-imvr/BCRNet)] [**`medi.`**] [**`pc.`**]
- Beyond Shadows: Learning Physics-inspired Ultrasound Confidence Maps from Sparse Annotations. [[PUB](https://doi.org/10.1007/978-3-032-05169-1_6)] [**`medi.`**] [**`dep.`**]
- BiMSRec: A Progressive Image Reconstruction Framework for Medical Image Fusion Guided by Multi-scale Deformation Fields. [[PUB](https://doi.org/10.1007/978-3-032-04937-7_5)]
- Boosting Medical Image Synthesis via Registration-Guided Consistency and Disentanglement Learning. [[PUB](https://doi.org/10.1007/978-3-032-04937-7_8)]
- Boundary-Aware Deformable Registration for MRI-Guided Radiotherapy. [[PUB](https://doi.org/10.1007/978-3-032-35046-6_7)] [**`medi.`**]
- Bridging Classical and Learning-based Iterative Registration through Deep Equilibrium Models. [[PUB](https://doi.org/10.1007/978-3-032-04947-6_9)]
- Cardiovascular Disease Classification Using Radiomics and Geometric Features from Cardiac CT. [[PUB](https://doi.org/10.1007/978-3-032-17734-6_10)] [[CODE](https://github.com/biomedia-mira/grc-net)] [**`medi.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Cascaded U-Net for Real-Time Deformable Registration in MRI-Guided Tumor Tracking. [[PUB](https://doi.org/10.1007/978-3-032-35046-6_6)] [**`medi.`**] [**`dep.`**]
- Construction of a Bi-Atrial Statistical Shape Atlas for In-Silico Population Studies. [[PUB](https://doi.org/10.1007/978-3-032-17734-6_20)] [**`medi.`**]
- Continuous Spatio-Temporal Representation with Implicit Neural Networks for Fetal Brain MRI Atlas Construction. [[PUB](https://doi.org/10.1007/978-3-032-05997-0_3)] [**`medi.`**] [**`dep.`**]
- Cross-Modality Supervised Prostate Segmentation on CBCT for Adaptive Radiotherapy. [[PUB](https://doi.org/10.1007/978-3-032-04978-0_12)] [[CODE](https://github.com/DKFZ-OpenMedPhys/3DcycleGANhttps://github.com/MIC-DKFZ/anatomy_informed_DA)] [**`medi.`**] [**`data.`**] [**`dep.`**]
- DARK: Dynamic Graphs Based Angle-Aware Registration of Knee Ultrasound Point Clouds. [[PUB](https://doi.org/10.1007/978-3-032-06329-8_9)] [**`medi.`**] [**`pc.`**] [**`dep.`**]
- Deep Biomechanically-Guided Interpolation for Keypoint-Based Brain Shift Registration. [[PUB](https://doi.org/10.1007/978-3-032-09784-2_11)] [[CODE](https://github.com/tiago-assis/Deep-Biomechanical-Interpolator)] [**`medi.`**] [**`pc.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Deep Learning-Based Segmentation of 3D Left Atrial Meshes from Electroanatomical Mapping. [[PUB](https://doi.org/10.1007/978-3-032-17734-6_22)] [**`medi.`**] [**`pc.`**] [**`dep.`**]
- Deformable Registration Framework for Augmented Reality-based Surgical Guidance in Head and Neck Tumor Resection. [[PUB](https://arxiv.org/pdf/2503.08802)]
- DEFUSE-MS: Deformation Field-Guided Spatiotemporal Graph-Based Framework for Multiple Sclerosis New Lesion Detection. [[PUB](https://doi.org/10.1007/978-3-032-05162-2_25)]
- Det-SAMReg: Few-Shot Medical Image Registration Using Vision Foundation Models. [[PUB](https://doi.org/10.1007/978-3-032-06329-8_8)] [[CODE](https://github.com/ymttt111/Det-SAMReg.git)] [**`medi.`**] [**`pc.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- DGMIR: Dual-Guided Multimodal Medical Image Registration based on Multi-view Augmentation and On-site Modality Removal. [[PUB](https://doi.org/10.1007/978-3-032-04927-8_15)] [**`medi.`**]
- Efficient Unsupervised Multimodal Brain MR Image Registration with Encoder-Only Network. [[PUB](https://doi.org/10.1007/978-3-032-25169-5_10)] [**`medi.`**]
- EG-Net: An Edge-Guided Network for Rigid Registration of Laparoscopic Low-Overlap Point Clouds. [[PUB](https://doi.org/10.1007/978-3-032-05127-1_16)]
- Estimating Bone Mineral Density and Muscle Mass from EOS Low Dose X-ray Imaging System. [[PUB](https://doi.org/10.1007/978-3-032-05141-7_17)] [**`medi.`**] [**`pc.`**] [**`data.`**] [**`dep.`**]
- EUReg: End-to-end Framework for Efficient 2D-3D Ultrasound Registration. [[PUB](https://doi.org/10.1007/978-3-032-04937-7_17)]
- Evaluation of Deformable Image Registration Under Alignment-Regularity Trade-Off. [[PUB](https://doi.org/10.1007/978-3-032-05663-4_1)] [**`medi.`**] [**`dep.`**]
- Fast Multi-label Parameterization of the Left Atrium by Learned Template Morphing. [[PUB](https://doi.org/10.1007/978-3-032-17734-6_25)] [**`medi.`**] [**`data.`**] [**`dep.`**]
- fastWDM3D: Fast and Accurate 3D Healthy Tissue Inpainting. [[PUB](https://doi.org/10.1007/978-3-032-05472-2_17)] [[CODE](https://github.com/AliciaDurrer/fastWDM3D)] [**`medi.`**] [**`data.`**] [**`dep.`**]
- FedCLAM: Client Adaptive Momentum with Foreground Intensity Matching for Federated Medical Image Segmentation. [[PUB](https://doi.org/10.1007/978-3-032-04978-0_24)] [[CODE](https://github.com/siomvas/FedCLAM)]
- Feeling the Stakes: Realism and Ecological Validity in User Research for Computer-Assisted Interventions. [[PUB](https://doi.org/10.1007/978-3-032-05185-1_19)] [**`medi.`**] [**`pc.`**]
- Flow Matching for Medical Image Synthesis: Bridging the Gap Between Speed and Quality. [[PUB](https://doi.org/10.1007/978-3-032-05325-1_21)] [**`medi.`**]
- Gabor-Based Neighborhood Descriptor for MRI-iUS Brain Image Registration. [[PUB](https://doi.org/10.1007/978-3-032-25169-5_3)] [**`medi.`**]
- Gaussian Primitive Optimized Deformable Retinal Image Registration. [[PUB](https://doi.org/10.1007/978-3-032-04965-0_21)] [**`medi.`**]
- Generalizable Learning-Based Image Registration via Self-supervised Multi-modal Representation Learning from Single-Modal Data. [[PUB](https://doi.org/10.1007/978-3-032-25169-5_8)] [**`medi.`**] [**`dep.`**]
- Generating Realistic Synthetic Motion Curves for MRI Retrospective Motion Correction. [[PUB](https://doi.org/10.1007/978-3-032-06103-4_11)] [**`medi.`**] [**`dep.`**]
- Groupwise Registration with Physics-Informed Test-Time Adaptation on Multi-Parametric Cardiac MRI. [[PUB](https://doi.org/10.1007/978-3-032-17734-6_18)] [**`medi.`**] [**`data.`**]
- Guiding Registration with Emergent Similarity from Pre-Trained Diffusion Models. [[PUB](https://doi.org/10.1007/978-3-032-04965-0_23)] [CODE](https://github.com/uncbiag/dgir)
- High-Order Progressive Trajectory Matching for Medical Image Dataset Distillation. [[PUB](https://doi.org/10.1007/978-3-032-05185-1_27)] [[CODE](https://github.com/Bian-jh/HoP-TM)]
- Implicit Deformable Medical Image Registration with Learnable Kernels. [[PUB](https://doi.org/10.1007/978-3-032-04937-7_24)] [**`medi.`**]
- In Gradients We Trust: NGF-Driven Registration for ReMIND 2025. [[PUB](https://doi.org/10.1007/978-3-032-25169-5_2)] [**`medi.`**]
- LDDMEm: Large Deformation Diffeomorphic Metric Embedding - Decoupling Shape Analysis from Image Registration. [[PUB](https://doi.org/10.1007/978-3-032-04947-6_31)] [**`medi.`**]
- Learning-Based CBCT-IOS Registration with PointNet++ and SVD. [[PUB](https://doi.org/10.1007/978-3-032-20711-1_17)] [**`medi.`**] [**`dep.`**]
- Marker-less Head Pose Tracking for Image-guided Cerebral Artery Navigation. [[PUB](https://doi.org/10.1007/978-3-032-05114-1_34)] [**`medi.`**] [**`nat.`**] [**`pc.`**] [**`data.`**]
- Markerless Tracking-Based Registration for Medical Image Motion Correction. [[PUB](https://doi.org/10.1007/978-3-032-06103-4_4)] [**`medi.`**]
- Mask2Surface: Motion Correction and Super-Resolution for Cardiac Surface Reconstruction Using Latent Diffusion. [[PUB](https://doi.org/10.1007/978-3-032-04937-7_32)]
- Masked Registration and Autoencoding of CT Images for Predictive Tibia Reconstruction. [[PUB](https://doi.org/10.1007/978-3-032-05472-2_11)] [[CODE](https://github.com/HongyouZhou/repair)] [**`medi.`**] [**`data.`**] [**`dep.`**]
- Mono-Modalizing Extremely Heterogeneous Multi-Modal Medical Image Registration. [[PUB](https://doi.org/10.1007/978-3-032-04971-1_41)] [CODE](https://github.com/MICV-yonsei/M2M-Reg) [**`medi.`**]
- Motion-Boundary-Driven Unsupervised Surgical Instrument Segmentation in Low-Quality Optical Flow. [[PUB](https://doi.org/10.1007/978-3-032-05114-1_36)]
- MRI Motion Artifact Correction via Frequency-Assisted Artifact Disentanglement and Confidence-Guided Knowledge Distillation. [[PUB](https://doi.org/10.1007/978-3-032-05169-1_38)] [**`medi.`**]
- Multi-stage CNN for Fast Registration of 3D Preoperative CTs to 2D Intraoperative X-Rays. [[PUB](https://doi.org/10.1007/978-3-032-09784-2_14)] [[CODE](https://github.com/fedefacente/LXPose.git)] [**`medi.`**] [**`dep.`**]
- Neural Space-Time Modeling for Motion-Corrected MR Reconstruction. [[PUB](https://doi.org/10.1007/978-3-032-06103-4_12)] [**`medi.`**] [**`data.`**]
- NeuroNetMix: A 3D Encoder-Decoder with Quasiseparable Mixing for Robust Lesion Segmentation in Traumatic Brain Injury. [[PUB](https://doi.org/10.1007/978-3-032-16370-7_30)] [**`medi.`**] [**`dep.`**]
- New Multimodal Similarity Measure for Image Registration via Modeling Local Functional Dependence with Linear Combination of Learned Basis Functions. [[PUB](https://doi.org/10.1007/978-3-032-04937-7_38)]
- Numerical Uncertainty in Linear Registration: An Experimental Study. [[PUB](https://doi.org/10.1007/978-3-032-06593-3_6)] [**`medi.`**]
- Point Set Registration Metrics Reloaded for Computer-Assisted Surgery. [[PUB](https://doi.org/10.1007/978-3-032-06774-6_24)] [**`medi.`**] [**`pc.`**] [**`data.`**]
- Probabilistic Inverse Consistent Image Registration Using Sparse Bayesian Network. [[PUB](https://doi.org/10.1007/978-3-032-04965-0_39)] [**`medi.`**]
- PromptReg: Universal Medical Image Registration via Task Prompt Learning and Domain Knowledge Transfer. [[PUB](https://doi.org/10.1007/978-3-032-04971-1_47)] [**`medi.`**]
- RadGS-Reg: Registering Spine CT with Biplanar X-rays via Joint 3D Radiative Gaussians Reconstruction and 3D/3D Registration. [[PUB](https://doi.org/10.1007/978-3-032-05114-1_44)] [[CODE](https://github.com/shenao1995/RadGS_Reg)]
- RDMR: Recursive Inference and Representation Disentanglement for Multimodal Large Deformation Registration. [[PUB](https://doi.org/10.1007/978-3-032-04947-6_49)] [**`medi.`**]
- Reconsidering Explicit Longitudinal Mammography Alignment for Enhanced Breast Cancer Risk Prediction. [[PUB](https://doi.org/10.1007/978-3-032-04937-7_47)] [[CODE](https://github.com/sot176/Longitudinal_Mammogram_Alignment)] [**`medi.`**] [**`dep.`**] [**`oth.`**]
- Register Anything: Estimating “Corresponding Prompts” for Segment Anything Model. [[PUB](https://doi.org/10.1007/978-3-032-04965-0_44)] [**`medi.`**] [**`rs.`**] [**`pc.`**] [**`data.`**] [**`dep.`**]
- Robust Rigid MRI-TRUS Registration in Prostate Cancer Using Attention-CNN and ICP. [[PUB](https://doi.org/10.1007/978-3-032-06329-8_7)] [**`medi.`**] [**`pc.`**] [**`dep.`**]
- Scalable Automated Framework for Left Atrial Appendage Segmentation, Clustering, and CFD Analysis. [[PUB](https://doi.org/10.1007/978-3-032-17734-6_13)] [**`medi.`**] [**`dep.`**]
- Semi-supervised CBCT-IOS Registration Using PointNetLK. [[PUB](https://doi.org/10.1007/978-3-032-20711-1_20)] [**`medi.`**] [**`dep.`**]
- Semi-supervised Liver Segmentation and Patch-Based Fibrosis Staging with Registration-Aided Multi-parametric MRI. [[PUB](https://doi.org/10.1007/978-3-032-16271-7_12)] [**`medi.`**] [**`dep.`**]
- Sparse-XM: Spine Pose Adjustment with RGB-D Bone Segmentation via Cross-Modality Label Transfer. [[PUB](https://doi.org/10.1007/978-3-032-05114-1_51)] [[CODE](https://github.com/wRossw/Sparse-XM-Spine-Pose-Adjustment)] [**`medi.`**] [**`pc.`**] [**`dep.`**]
- Spatial regularisation for improved accuracy and interpretability in keypoint-based registration. [[PUB](https://doi.org/10.1007/978-3-032-05185-1_56)] [CODE](https://github.com/BenBillot/spatial_regularisation)
- Strategies for Robust Deep Learning Based Deformable Registration. [[PUB](https://doi.org/10.1007/978-3-032-25169-5_5)] [**`medi.`**] [**`dep.`**]
- Structure-Preserve Expansion for Medical Image Registration with Minimal Overlap. [[PUB](https://doi.org/10.1007/978-3-032-04965-0_51)] [**`medi.`**]
- Swin-CNN Hybrid Framework for Enhanced Deformable Image Registration. [[PUB](https://doi.org/10.1007/978-3-032-25169-5_9)] [**`medi.`**] [**`dep.`**]
- Temporal Differential Fields for 4D Motion Modeling via Image-to-Video Synthesis. [[PUB](https://doi.org/10.1007/978-3-032-05114-1_58)] [[CODE](https://github.com/AlexYouXin/Mo-Diff)] [**`medi.`**] [**`dep.`**]
- The Impact of Biomechanical Quantities on PINNs-Based Medical Image Registration. [[PUB](https://doi.org/10.1007/978-3-032-06329-8_10)] [[CODE](https://github.com/Msx00/PINNs-for-Point-Set-Registration.git)] [**`medi.`**] [**`pc.`**] [**`data.`**] [**`dep.`**]
- Towards Patient-Specific Deformable Registration in Laparoscopic Surgery. [[PUB](https://doi.org/10.1007/978-3-032-05114-1_61)]
- Unleashing the Power of Intensity Augmentation for Multi-modal Image Registration. [[PUB](https://doi.org/10.1007/978-3-032-25169-5_6)] [**`medi.`**]
- Unsupervised MR-US Multimodal Image Registration with Multilevel Correlation Pyramidal Optimization. [[PUB](https://doi.org/10.1007/978-3-032-25169-5_1)] [[CODE](https://github.com/wjiazheng/MCPO)] [**`medi.`**] [**`data.`**] [**`oth.`**]
- Unsupervised OCT Image Interpolation Using Deformable Registration and generative models. [[PUB](https://doi.org/10.1007/978-3-032-04965-0_62)] [**`medi.`**]
- Vascular Photoacoustic Volume Registration via 2D Feature Matching with Reverse Mapping Based on Maximum Intensity Projection. [[PUB](https://doi.org/10.1007/978-3-032-05325-1_62)] [**`medi.`**]
- Veriserum: A dual-plane fluoroscopic dataset with knee implant phantoms for deep learning in medical imaging. [[PUB](https://doi.org/10.1007/978-3-032-05169-1_62)] [[CODE](https://github.com/wjh19990923/veriserum)] [**`medi.`**] [**`pc.`**] [**`data.`**] [**`dep.`**]
- VIOLET: Volumetric Image registration via Optimization and Learning for Efficient image Translation. [[PUB](https://doi.org/10.1007/978-3-032-05573-6_9)] [**`medi.`**]
- VoxelOpt: Voxel-Adaptive Message Passing for Discrete Optimization in Deformable Abdominal CT Registration. [[PUB](https://doi.org/10.1007/978-3-032-04965-0_63)] [CODE](https://github.com/tinymilky/VoxelOpt)
- Weakly-Supervised 2D/3D Image Registration via Differentiable X-ray Rendering and ROI Segmentation. [[PUB](https://doi.org/10.1007/978-3-032-04984-1_62)] [[CODE](https://github.com/eigenvivek/DiffPose)]
- X-RAFT: Cross-Modal Non-rigid Registration of Blue and White Light Neurosurgical Hyperspectral Images. [[PUB](https://doi.org/10.1007/978-3-032-09784-2_15)] [**`medi.`**] [**`rs.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Zero-Shot Multi-Contrast Brain MRI Registration by Intensity Randomizing T1-Weighted MRI (LUMIR25). [[PUB](https://doi.org/10.1007/978-3-032-25169-5_4)] [**`medi.`**] [**`data.`**] [**`dep.`**]
- øperatorname cIDIR: Conditioned Implicit Neural Representation for Regularized Deformable Image Registration. [[PUB](https://doi.org/10.1007/978-3-032-06103-4_9)] [**`medi.`**] [**`data.`**] [**`dep.`**]

### IPMI
- GSSD: A Self-distillation Paradigm with Gradient Surgery for End-to-End Deformable Image Registration. [[PUB](https://doi.org/10.1007/978-3-031-96628-6_5)]
- Medical Image Registration Meets Vision Foundation Model: Prototype Learning and Contour Awareness. [[PUB](https://doi.org/10.1007/978-3-031-96628-6_6)] [[CODE](https://github.com/HaoXu0507/IPMI25-SAM-Assisted-Registration)]
- Unsupervised Deformable Image Registration with Structural Nonparametric Smoothing. [[PUB](https://doi.org/10.1007/978-3-031-96628-6_8)] [**`medi.`**]
- Vascular-Topology-Aware Deep Structure Matching for 2D DSA and 3D CTA Rigid Registration. [[PUB](https://doi.org/10.1007/978-3-031-96628-6_7)] [**`medi.`**]

### JBHI
- $\text{MR}{2}$-Net: Retinal OCTA Image Stitching via Multi-Scale Representation Learning and Dynamic Location Guidance. [[PUB](https://doi.org/10.1109/JBHI.2024.3467256)]
- A Novel 3D Camera-Based ECG-Imaging System for Electrode Position Discovery and Heart-Torso Registration. [[PUB](https://doi.org/10.1109/JBHI.2024.3520486)] [**`medi.`**]
- CorrMorph: Unsupervised Deformable Brain MRI Registration Based on Correlation Mining. [[PUB](https://doi.org/10.1109/JBHI.2024.3508719)]
- Evaluating Image Matching With Robust Estimators: Bridging Natural and Surgical Domains to Enhance Scene Understanding. [[PUB](https://doi.org/10.1109/JBHI.2025.3621335)]
- FE-DIC-Based Motion and Intensity Correction for Enhanced CEST-MRI Registration. [[PUB](https://doi.org/10.1109/jbhi.2025.3574356)]
- FIND: A Framework for Iterative to Non-Iterative Distillation for Lightweight Deformable Registration. [[PUB](https://doi.org/10.1109/JBHI.2025.3556676)]
- MRRM: Advanced Biomarker Alignment in Multi-Staining Pathology Images via Multi-Scale Ring Rotation-Invariant Matching. [[PUB](https://doi.org/10.1109/JBHI.2024.3487630)]
- Pathological Image Segmentation of Breast Cancer via Template Matching. [[PUB](https://doi.org/10.1109/JBHI.2025.3578303)]
- SFM-Net: Semantic Feature-Based Multi-Stage Network for Unsupervised Image Registration. [[PUB](https://doi.org/10.1109/JBHI.2024.3524361)]
- Unified Model for Children&apos;s Brain Image Segmentation With Co-Registration Framework Guided by Longitudinal MRI. [[PUB](https://doi.org/10.1109/JBHI.2024.3393974)]

### MM
- Cycle-Consistent Mamba-Based Registration-Fusion Joint Network for Unregistered Hyperspectral Image Super-Resolution. [[PUB](https://doi.org/10.1145/3746027.3755406)] [[CODE](https://github.com/Jiahuiqu/CCM-RFJN)]
- Domain Crossover Non-Rigid Registration for 3D Human Meshes. [[PUB](https://doi.org/10.1145/3746027.3754705)] [**`data.`**]
- Dual-Granularity Cross-Modal Identity Association for Weakly-Supervised Text-to-Person Image Matching. [[PUB](https://doi.org/10.1145/3746027.3755834)] [[CODE](https://github.com/syl6312/DGCMIA)]
- FGRFlow: Learning Fine-Grained Rigidity Scene Flow from 4D Radar Point Cloud. [[PUB](https://doi.org/10.1145/3746027.3755042)] [**`pc.`**] [**`data.`**] [**`oth.`**]
- Look Beyond: Two-Stage Scene View Generation via Panorama and Video Diffusion. [[PUB](https://doi.org/10.1145/3746027.3754779)] [[CODE](https://github.com/YiGuYT/LookBeyond)]
- Regist3R: Incremental Registration with Stereo Foundation Model. [[PUB](https://doi.org/10.1145/3746027.3755466)]
- TiP4GEN: Text to Immersive Panorama 4D Scene Generation. [[PUB](https://doi.org/10.1145/3746027.3754704)] [**`pc.`**] [**`dep.`**] [**`oth.`**]
- Toward a Training-Free Plug-and-Play Refinement Framework for Infrared and Visible Image Registration and Fusion. [[PUB](https://doi.org/10.1145/3746027.3755087)] [[CODE](https://github.com/pubyLu/TRACE)] [**`dep.`**]

### CCS
- Exposing the Roots of DNS Abuse: A Data-Driven Analysis of Key Factors Behind Phishing Domain Registrations. [[PUB](https://doi.org/10.1145/3719027.3744869)]

### ICDE
- CrossETR: A Semantic-Driven Framework for Entity Matching Across Images and Graph. [[PUB](https://doi.org/10.1109/ICDE65448.2025.00054)]
- Description-Similarity Rules: Towards Flexible Feature Engineering for Entity Matching. [[PUB](https://doi.org/10.1109/ICDE65448.2025.00008)] [**`dep.`**]

### KDD
- Improving Subgraph Matching by Combining Algorithms and Graph Neural Networks. [[PUB](https://doi.org/10.1145/3711896.3737006)] [**`dep.`**] [**`oth.`**]
- LinkSAGE: Optimizing Job Matching Using Graph Neural Networks. [[PUB](https://doi.org/10.1145/3690624.3709396)] [**`dep.`**]
- RegCheck: A Real-Time Approach for Flagging Potentially Malicious Domain Name Registrations. [[PUB](https://doi.org/10.1145/3711896.3737260)]

### NDSS
- The Guardians of Name Street: Studying the Defensive Registration Practices of the Fortune 500. [[PUB](https://www.ndss-symposium.org/ndss-paper/the-guardians-of-name-street-studying-the-defensive-registration-practices-of-the-fortune-500/)] [**`dep.`**]

### SIGIR
- Beyond General Alignment: Fine-Grained Entity-Centric Image-Text Matching with Multimodal Attentive Experts. [[PUB](https://doi.org/10.1145/3726302.3729902)] [[CODE](https://github.com/wangyxxjtu/ETE)]
- Enhancing the Patent Matching Capability of Large Language Models via the Memory Graph. [[PUB](https://doi.org/10.1145/3726302.3729970)] [[CODE](https://github.com/NEUIR/MemGraph)] [**`data.`**] [**`dep.`**]
- Stitching Inner Product and Euclidean Metrics for Topology-aware Maximum Inner Product Search. [[PUB](https://doi.org/10.1145/3726302.3730088)] [**`data.`**] [**`oth.`**]

### SOSP
- TRIP: Coercion-resistant Registration for E-Voting with Verifiability and Usability in Votegral. [[PUB](https://doi.org/10.1145/3731569.3764837)]

### WWW
- Graph Embeddings Meet Link Keys Discovery for Entity Matching. [[PUB](https://doi.org/10.1145/3696410.3714581)]
- The DenseCap-Guided Attention Network For Image-Text Matching. [[PUB](https://doi.org/10.1145/3701716.3717564)]

### AISTATS
- Perfect Recovery for Random Geometric Graph Matching with Shallow Graph Neural Networks. [[PUB](https://proceedings.mlr.press/v258/liu25c.html)] [**`dep.`**] [**`oth.`**]

### COLING
- Fine-Grained Features-based Code Search for Precise Query-Code Matching. [[PUB](https://aclanthology.org/2025.coling-main.482/)] [**`dep.`**]

### COLT
- Robust random graph matching in Gaussian models via vector approximate message passing. [[PUB](https://proceedings.mlr.press/v291/li25a.html)] [**`oth.`**]

### EMNLP
- (Almost) Free Modality Stitching of Foundation Models. [[PUB](https://aclanthology.org/2025.emnlp-main.1001/)] [**`dep.`**] [**`oth.`**]
- Graph-Reward-SQL: Execution-Free Reinforcement Learning for Text-to-SQL via Graph Matching and Stepwise Reward. [[PUB](https://aclanthology.org/2025.findings-emnlp.694/)] [[CODE](https://github.com/taoyds/test-suite-sql-eval)] [**`dep.`**] [**`oth.`**]
- MOSAIC: Modeling Social AI for Content Dissemination and Regulation in Multi-Agent Simulations. [[PUB](https://aclanthology.org/2025.emnlp-main.325/)] [[CODE](https://github.com/anonymouspaperrepo/mosaic-submission)] [**`dep.`**] [**`oth.`**]

### JMLR
- Pygmtools: A Python Graph Matching Toolkit. [[PUB](https://jmlr.org/papers/v25/23-0572.html)] [**`dep.`**] [**`oth.`**]
- Seeded Graph Matching for the Correlated Gaussian Wigner Model via the Projected Power Method. [[PUB](https://jmlr.org/papers/v25/22-0402.html)] [**`oth.`**]

### NAACL
- Multimodal Needle in a Haystack: Benchmarking Long-Context Capability of Multimodal Large Language Models. [[PUB](https://aclanthology.org/2025.naacl-long.166/)] [[CODE](https://github.com/Wang-ML-Lab/multimodal-needle-in-a-haystack)] [**`data.`**] [**`dep.`**] [**`oth.`**]

### STOC
- Correlation Clustering and (De)Sparsification: Graph Sketches Can Match Classical Algorithms. [[PUB](https://doi.org/10.1145/3717823.3718194)]

### TCAD
- Compact Geometric Feature Representation for Improved Capacitance Pattern-Matching in Parasitic Extraction. [[PUB](https://doi.org/10.1109/TCAD.2025.3536380)]
- SMART: Graph Learning-Boosted Subcircuit Matching for Large-Scale Analog Circuits. [[PUB](https://doi.org/10.1109/TCAD.2025.3549701)] [**`dep.`**]

### USENIX Security
- REVDECODE: Enhancing Binary Function Matching with Context-Aware Graph Representations and Relevance Decoding. [[PUB](https://www.usenix.org/conference/usenixsecurity25/presentation/ren)]

## 2024

### CVPR
- 360DVD: Controllable Panorama Video Generation with 360-Degree Video Diffusion Model. [[PUB](https://doi.org/10.1109/CVPR52733.2024.00660)]
- 3DSFLabelling: Boosting 3D Scene Flow Estimation by Pseudo Auto-labelling. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01437)] [[CODE](https://github.com/jiangchaokang/3dsflabelling)] [**`pc.`**] [**`data.`**] [**`oth.`**]
- Adaptive Multi-Modal Cross-Entropy Loss for Stereo Matching. [[PUB](https://doi.org/10.1109/CVPR52733.2024.00491)] [[CODE](https://github.com/xxxupeng/ADL)] [**`dep.`**] [**`oth.`**]
- ADFactory: An Effective Framework for Generalizing Optical Flow With NeRF. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01946)] [[CODE](https://github.com/HanLingsgjk/UnifiedGeneralization)]
- Bi-level Learning of Task-Specific Decoders for Joint Registration and One-Shot Medical Image Segmentation. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01114)] [[CODE](https://github.com/Coradlut/Bi-JROS)]
- Bring Event into RGB and LiDAR: Hierarchical Visual-Motion Fusion for Scene Flow. [[PUB](https://doi.org/10.1109/CVPR52733.2024.02500)] [**`pc.`**] [**`oth.`**]
- Characteristics Matching Based Hash Codes Generation for Efficient Fine-Grained Image Retrieval. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01635)] [**`dep.`**]
- CoDeF: Content Deformation Fields for Temporally Consistent Video Processing. [[PUB](https://doi.org/10.1109/CVPR52733.2024.00773)] [**`oth.`**]
- ColorPCR: Color Point Cloud Registration with Multi-Stage Geometric-Color Fusion. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01990)] [**`pc.`**]
- Composing Object Relations and Attributes for Image-Text Matching. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01361)] [[CODE](https://github.com/vkhoi/cora_cvpr24)] [**`dep.`**]
- Correlation-aware Coarse-to-fine MLPs for Deformable Medical Image Registration. [[PUB](https://doi.org/10.1109/CVPR52733.2024.00921)]
- Correspondence-Free Non-Rigid Point Set Registration Using Unsupervised Clustering Analysis. [[PUB](https://doi.org/10.1109/CVPR52733.2024.02003)]
- Diffeomorphic Template Registration for Atmospheric Turbulence Mitigation. [[PUB](https://doi.org/10.1109/CVPR52733.2024.02372)] [**`oth.`**]
- DifFlow3D: Toward Robust Uncertainty-Aware Scene Flow Estimation with Iterative Diffusion-Based Refinement. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01431)] [[CODE](https://github.com/IRMVLab/DifFlow3D)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- DreamMatcher: Appearance Matching Self-Attention for Semantically-Consistent Text-to-Image Personalization. [[PUB](https://doi.org/10.1109/CVPR52733.2024.00774)] [**`dep.`**]
- Dynamic Cues-Assisted Transformer for Robust Point Cloud Registration. [[PUB](https://doi.org/10.1109/CVPR52733.2024.02050)]
- Efficient LoFTR: Semi-Dense Local Feature Matching with Sparse-Like Speed. [[PUB](https://doi.org/10.1109/CVPR52733.2024.02047)] [**`pc.`**] [**`dep.`**]
- Efficient Meshflow and Optical Flow Estimation from Event Cameras. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01816)] [[CODE](https://github.com/boomluo02/EEMFlow)]
- Exact Fusion via Feature Distribution Matching for Few-Shot Image Generation. [[PUB](https://doi.org/10.1109/CVPR52733.2024.00801)] [**`dep.`**]
- Extend Your Own Correspondences: Unsupervised Distant Point Cloud Registration by Progressive Distance Extension. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01967)] [**`pc.`**]
- FastMAC: Stochastic Spectral Sampling of Correspondence Graph. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01691)] [[CODE](https://github.com/Forrest-110/FastMAC)] [**`pc.`**]
- FlowDiffuser: Advancing Optical Flow Estimation with Diffusion Models. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01813)] [[CODE](https://github.com/LA30/FlowDiffuser)]
- FlowTrack: Revisiting Optical Flow for Long-Range Dense Tracking. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01823)]
- FlowVid: Taming Imperfect Optical Flows for Consistent Video-to-Video Synthesis. [[PUB](https://doi.org/10.1109/CVPR52733.2024.00784)]
- From a Bird&apos;s Eye View to See: Joint Camera and Subject Registration without the Camera Calibration. [[PUB](https://doi.org/10.1109/CVPR52733.2024.00088)]
- From a Bird's Eye View to See: Joint Camera and Subject Registration without the Camera Calibration. [[PUB](https://ieeexplore.ieee.org/document/10657684)]
- H-ViT: A Hierarchical Vision Transformer for Deformable Image Registration. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01094)]
- ICP-Flow: LiDAR Scene Flow Estimation with ICP. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01468)]
- IIRP-Net: Iterative Inference Residual Pyramid Network for Enhanced Image Registration. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01097)] [[CODE](https://github.com/Torbjorn1997/IIRP-Net)] [**`dep.`**]
- Image-to-Image Matching via Foundation Models: A New Perspective for Open-Vocabulary Semantic Segmentation. [[PUB](https://doi.org/10.1109/CVPR52733.2024.00379)]
- Inlier Confidence Calibration for Point Cloud Registration. [[PUB](https://doi.org/10.1109/CVPR52733.2024.00508)] [**`pc.`**]
- Intraoperative 2D/3D Image Registration via Differentiable X-Ray Rendering. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01108)] [[CODE](https://github.com/eigenvivek/DiffPose)]
- Learning Instance-Aware Correspondences for Robust Multi-Instance Point Cloud Registration in Cluttered Scenes. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01854)] [[CODE](https://github.com/zhiyuanYU134/MIRETR)]
- Learning Intra-view and Cross-view Geometric Knowledge for Stereo Matching. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01961)] [[CODE](https://github.com/DFSDDDDD1199/ICGNet)] [**`oth.`**]
- LoS: Local Structure-Guided Stereo Matching. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01867)] [**`data.`**] [**`oth.`**]
- Matching 2D Images in 3D: Metric Relative Pose from Metric Correspondences. [[PUB](https://doi.org/10.1109/CVPR52733.2024.00464)] [**`data.`**]
- MatchU: Matching Unseen Objects for 6D Pose Estimation from RGB-D Images. [[PUB](https://doi.org/10.1109/CVPR52733.2024.00962)]
- MemFlow: Optical Flow Estimation and Prediction with Memory. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01804)]
- MoCha-Stereo: Motif Channel Attention Network for Stereo Matching. [[PUB](https://doi.org/10.1109/CVPR52733.2024.02623)] [[CODE](https://github.com/ZYangChen/MoCha-Stereo)] [**`dep.`**] [**`oth.`**]
- Modality-Agnostic Structural Image Representation Learning for Deformable Multi-Modality Medical Image Registration. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01066)]
- Mosaic-SDF for 3D Generative Models. [[PUB](https://doi.org/10.1109/CVPR52733.2024.00443)]
- Multiway Point Cloud Mosaicking with Diffusion and Global Optimization. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01969)] [[CODE](https://github.com/jinsz/Multiway-Point-Cloud-Mosaicking-with-Diffusion-and-Global-Optimization)]
- NeRFDeformer: NeRF Transformation from a Single View via 3D Scene Flows. [[PUB](https://doi.org/10.1109/CVPR52733.2024.00980)] [[CODE](https://github.com/nerfdeformer/nerfdeformer)] [**`data.`**] [**`oth.`**]
- Neural Markov Random Field for Stereo Matching. [[PUB](https://doi.org/10.1109/CVPR52733.2024.00522)] [[CODE](https://github.com/aeolusguan/NMRF)] [**`dep.`**] [**`oth.`**]
- OCAI: Improving Optical Flow Estimation by Occlusion and Consistency Aware Interpolation. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01831)]
- OmniGlue: Generalizable Feature Matching with Foundation Model Guidance. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01878)] [[CODE](https://github.com/google-research/omniglue)] [**`rs.`**] [**`dep.`**] [**`oth.`**]
- On the Estimation of Image-Matching Uncertainty in Visual Place Recognition. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01680)]
- RecDiffusion: Rectangling for Image Stitching with Diffusion Models. [[PUB](https://doi.org/10.1109/CVPR52733.2024.00260)] [[CODE](https://github.com/haippp/RecDiffusion)]
- Robust Synthetic-to-Real Transfer for Stereo Matching. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01914)] [[CODE](https://github.com/jiaw-z/dkt-stereo)] [**`dep.`**] [**`oth.`**]
- RoMa: Robust Dense Feature Matching. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01871)] [[CODE](https://github.com/parskatt/roma)] [**`data.`**] [**`dep.`**]
- Scalable 3D Registration via Truncated Entry-Wise Absolute Residuals. [[PUB](https://doi.org/10.1109/CVPR52733.2024.02594)] [**`pc.`**]
- Selective-Stereo: Adaptive Frequency Information Selection for Stereo Matching. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01863)] [[CODE](https://github.com/Windsrain/Selective-Stereo)] [**`oth.`**]
- SG-PGM: Partial Graph Matching Network with Semantic Geometric Fusion for 3D Scene Graph Alignment and Its Downstream Tasks. [[PUB](https://doi.org/10.1109/CVPR52733.2024.02683)] [[CODE](https://github.com/dfki-av/sg-pgm.git)] [**`pc.`**] [**`dep.`**] [**`oth.`**]
- Taming Stable Diffusion for Text to 360° Panorama Image Generation. [[PUB](https://doi.org/10.1109/CVPR52733.2024.00607)]
- Text-to-Image Diffusion Models are Great Sketch-Photo Matchmakers. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01592)]
- UnSAMFlow: Unsupervised Optical Flow Guided by Segment Anything Model. [[PUB](https://doi.org/10.1109/CVPR52733.2024.01800)]
- XFeat: Accelerated Features for Lightweight Image Matching. [[PUB](https://doi.org/10.1109/CVPR52733.2024.00259)]

### ECCV
- Adaptive Correspondence Scoring for Unsupervised Medical Image Registration. [[PUB](https://doi.org/10.1007/978-3-031-72920-1_5)]
- BlinkVision: A Benchmark for Optical Flow, Scene Flow and Point Tracking Estimation Using RGB Frames and Events. [[PUB](https://doi.org/10.1007/978-3-031-72855-6_2)]
- BurstM: Deep Burst Multi-scale SR Using Fourier Space with Optical Flow. [[PUB](https://doi.org/10.1007/978-3-031-72946-1_26)] [[CODE](https://github.com/Egkang-Luis/burstm)] [**`oth.`**]
- Correspondence-Free SE(3) Point Cloud Registration in RKHS via Unsupervised Equivariant Learning. [[PUB](https://doi.org/10.1007/978-3-031-73223-2_5)] [**`pc.`**]
- Cross-View Image Geo-Localization with Panorama-BEV Co-retrieval Network. [[PUB](https://doi.org/10.1007/978-3-031-72913-3_5)] [[CODE](https://github.com/yejy53/EP-BEV)]
- Diff-Reg: Diffusion Model in Doubly Stochastic Matrix Space for Registration Problem. [[PUB](https://doi.org/10.1007/978-3-031-73650-6_10)] [**`dep.`**]
- EcoMatcher: Efficient Clustering Oriented Matcher for Detector-Free Image Matching. [[PUB](https://doi.org/10.1007/978-3-031-73113-6_20)] [**`oth.`**]
- Eliminating Warping Shakes for Unsupervised Online Video Stitching. [[PUB](https://doi.org/10.1007/978-3-031-73235-5_22)] [[CODE](https://github.com/nie-lang/StabStitch)]
- Equi-GSPR: Equivariant SE(3) Graph Network Model for Sparse Point Cloud Registration. [[PUB](https://doi.org/10.1007/978-3-031-73235-5_9)]
- Fast Registration of Photorealistic Avatars for VR Facial Animation. [[PUB](https://doi.org/10.1007/978-3-031-73033-7_23)]
- Finding NeMo: Negative-Mined Mosaic Augmentation for Referring Image Segmentation. [[PUB](https://doi.org/10.1007/978-3-031-72890-7_8)]
- GaussReg: Fast 3D Registration with Gaussian Splatting. [[PUB](https://doi.org/10.1007/978-3-031-72633-0_23)] [**`pc.`**]
- Grounding Image Matching in 3D with MASt3R. [[PUB](https://doi.org/10.1007/978-3-031-73220-1_5)]
- LayeredFlow: A Real-World Benchmark for Non-Lambertian Multi-layer Optical Flow. [[PUB](https://doi.org/10.1007/978-3-031-72627-9_27)]
- MaRINeR: Enhancing Novel Views by Matching Rendered Images with Nearby References. [[PUB](https://doi.org/10.1007/978-3-031-72673-6_5)] [**`pc.`**]
- ML-SemReg: Boosting Point Cloud Registration with Multi-level Semantic Consistency. [[PUB](https://doi.org/10.1007/978-3-031-72784-9_2)] [**`pc.`**]
- NePhi: Neural Deformation Fields for Approximately Diffeomorphic Medical Image Registration. [[PUB](https://doi.org/10.1007/978-3-031-73223-2_13)]
- NICP: Neural ICP for 3D Human Registration at Scale. [[PUB](https://doi.org/10.1007/978-3-031-73636-0_16)]
- PairingNet: A Learning-Based Pair-Searching and -Matching Network for Image Fragments. [[PUB](https://doi.org/10.1007/978-3-031-73202-7_14)] [**`dep.`**]
- PARE-Net: Position-Aware Rotation-Equivariant Networks for Robust Point Cloud Registration. [[PUB](https://doi.org/10.1007/978-3-031-72904-1_17)] [[CODE](https://github.com/yaorz97/PARENet)] [**`pc.`**]
- PointRegGPT: Boosting 3D Point Cloud Registration Using Generative Point-Cloud Pairs for Training. [[PUB](https://doi.org/10.1007/978-3-031-72983-6_16)] [[CODE](https://github.com/Chen-Suyi/PointRegGPT)]
- Real-Data-Driven 2000 FPS Color Video from Mosaicked Chromatic Spikes. [[PUB](https://doi.org/10.1007/978-3-031-73254-6_18)]
- Retargeting Visual Data with Deformation Fields. [[PUB](https://doi.org/10.1007/978-3-031-72949-2_16)] [**`oth.`**]
- RGBD GS-ICP SLAM. [[PUB](https://doi.org/10.1007/978-3-031-72764-1_11)] [**`pc.`**]
- SEA-RAFT: Simple, Efficient, Accurate RAFT for Optical Flow. [[PUB](https://doi.org/10.1007/978-3-031-72667-5_3)] [[CODE](https://github.com/princeton-vl/SEA-RAFT)]
- SeFlow: A Self-supervised Scene Flow Method in Autonomous Driving. [[PUB](https://doi.org/10.1007/978-3-031-73232-4_20)] [[CODE](https://github.com/kth-rpl/deflow)] [**`pc.`**] [**`dep.`**] [**`oth.`**]
- SemReg: Semantics Constrained Point Cloud Registration. [[PUB](https://doi.org/10.1007/978-3-031-72940-9_17)] [**`pc.`**]
- UMERegRobust - Universal Manifold Embedding Compatible Features for Robust Point Cloud Registration. [[PUB](https://doi.org/10.1007/978-3-031-73016-0_21)] [**`pc.`**]
- Unsupervised Multi-modal Medical Image Registration via Invertible Translation. [[PUB](https://doi.org/10.1007/978-3-031-72751-1_2)] [**`medi.`**]
- VF-NeRF: Viewshed Fields for Rigid NeRF Registration. [[PUB](https://doi.org/10.1007/978-3-031-73027-6_10)] [**`pc.`**]
- Weakly-Supervised Camera Localization by Ground-to-Satellite Image Registration. [[PUB](https://doi.org/10.1007/978-3-031-72673-6_3)]

### NeurIPS
- 3D Focusing-and-Matching Network for Multi-Instance Point Cloud Registration. [[PUB](http://papers.nips.cc/paper_files/paper/2024/hash/cc52950239c3129464b0a6e379e2a9b0-Abstract-Conference.html)] [[CODE](https://github.com/zlynpu/3DFMNet)]
- A Consistency-Aware Spot-Guided Transformer for Versatile and Hierarchical Point Cloud Registration. [[PUB](http://papers.nips.cc/paper_files/paper/2024/hash/821a6e5681b072351fd3c21fac44739a-Abstract-Conference.html)]
- A robust inlier identification algorithm for point cloud registration via 𝓁0-minimization. [[PUB](http://papers.nips.cc/paper_files/paper/2024/hash/735c847a07bf6dd4486ca1ace242a88c-Abstract-Conference.html)]
- An eye for an ear: zero-shot audio description leveraging an image captioner with audio-visual token distribution matching. [[PUB](http://papers.nips.cc/paper_files/paper/2024/hash/4426af45e987692abf1b80108951ff8a-Abstract-Conference.html)]
- CoMat: Aligning Text-to-Image Diffusion Model with Image-to-Text Concept Matching. [[PUB](http://papers.nips.cc/paper_files/paper/2024/hash/8b54ecd9823fff6d37e61ece8f87e534-Abstract-Conference.html)] [**`dep.`**]
- Deep Learning in Medical Image Registration: Magic or Mirage?. [[PUB](http://papers.nips.cc/paper_files/paper/2024/hash/c3fe2a07ec47b89c50e89706d2e23358-Abstract-Conference.html)]
- DiffPano: Scalable and Consistent Text to Panorama Generation with Spherical Epipolar-Aware Diffusion. [[PUB](https://papers.nips.cc/paper_files/paper/2024/hash/02c1d1d33dbfbaf03b3971bb542e72e2-Abstract-Conference.html)] [[CODE](https://github.com/zju3dv/diffpano)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- DiffSF: Diffusion Models for Scene Flow Estimation. [[PUB](https://papers.nips.cc/paper_files/paper/2024/hash/c97cc8d9005fdd3ad090afa6d1a5025c-Abstract-Conference.html)] [[CODE](https://github.com/ZhangYushan3/DiffSF)] [**`pc.`**] [**`dep.`**] [**`oth.`**]
- Efficient Graph Matching for Correlated Stochastic Block Models. [[PUB](https://papers.nips.cc/paper_files/paper/2024/hash/d33b177b69425e7685b0b1c05bd2a5e4-Abstract-Conference.html)] [**`data.`**] [**`oth.`**]
- ETO:Efficient Transformer-based Local Feature Matching by Organizing Multiple Homography Hypotheses. [[PUB](https://papers.nips.cc/paper_files/paper/2024/hash/6efa2dea10bd60e68c9a98b35a1099f3-Abstract-Conference.html)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- GeoNLF: Geometry guided Pose-Free Neural LiDAR Fields. [[PUB](https://papers.nips.cc/paper_files/paper/2024/hash/86ab6927ee4ae9bde4247793c46797c7-Abstract-Conference.html)] [**`pc.`**]
- Hierarchical Object-Aware Dual-Level Contrastive Learning for Domain Generalized Stereo Matching. [[PUB](https://papers.nips.cc/paper_files/paper/2024/hash/ee5bb72130c332c3d4bf8d231e617506-Abstract-Conference.html)] [[CODE](https://github.com/joshmiao/HODC)] [**`dep.`**] [**`oth.`**]
- Improved Distribution Matching Distillation for Fast Image Synthesis. [[PUB](http://papers.nips.cc/paper_files/paper/2024/hash/54dcf25318f9de5a7a01f0a4125c541e-Abstract-Conference.html)]
- Induced Model Matching: Restricted Models Help Train Full-Featured Models. [[PUB](https://papers.nips.cc/paper_files/paper/2024/hash/7279908471a7dd4898d2715f7c6a7413-Abstract-Conference.html)] [[CODE](https://github.com/uicdice/imm-language-modeling)] [**`data.`**] [**`dep.`**]
- Iteratively Refined Early Interaction Alignment for Subgraph Matching based Graph Retrieval. [[PUB](https://papers.nips.cc/paper_files/paper/2024/hash/8dc8a46f3981224217d32eb3f8362998-Abstract-Conference.html)] [[CODE](https://github.com/structlearning/isonetpp)] [**`dep.`**] [**`oth.`**]
- Mining and Transferring Feature-Geometry Coherence for Unsupervised Point Cloud Registration. [[PUB](http://papers.nips.cc/paper_files/paper/2024/hash/3e9034dd5420660d86c8c360c35a895e-Abstract-Conference.html)] [**`pc.`**]
- Multi-scale Consistency for Robust 3D Registration via Hierarchical Sinkhorn Tree. [[PUB](http://papers.nips.cc/paper_files/paper/2024/hash/a70ee7ea485e4fd36abbfc4adf591c28-Abstract-Conference.html)] [**`pc.`**]
- NeuralClothSim: Neural Deformation Fields Meet the Thin Shell Theory. [[PUB](http://papers.nips.cc/paper_files/paper/2024/hash/c7649eeb93d2fad0ced9a3b974260710-Abstract-Conference.html)]
- NeuroGauss4D-PCI: 4D Neural Fields and Gaussian Deformation Fields for Point Cloud Interpolation. [[PUB](http://papers.nips.cc/paper_files/paper/2024/hash/aa9508b2577e0d9c824da9e2e27fe9d6-Abstract-Conference.html)] [[CODE](https://github.com/jiangchaokang/NeuroGauss4D-PCI)]
- Reconstructing the Image Stitching Pipeline: Integrating Fusion and Rectangling into a Unified Inpainting Model. [[PUB](http://papers.nips.cc/paper_files/paper/2024/hash/dfa1106ea7065899b13f2be9da04efb4-Abstract-Conference.html)] [[CODE](https://github.com/yayoyo66/SRStitcher)]
- StreamFlow: Streamlined Multi-Frame Optical Flow Estimation for Video Sequences. [[PUB](http://papers.nips.cc/paper_files/paper/2024/hash/116a952bc0a8cb03113408c1a215be7c-Abstract-Conference.html)] [[CODE](https://github.com/littlespray/StreamFlow)]
- Unsupervised Homography Estimation on Multimodal Image Pair via Alternating Optimization. [[PUB](https://papers.nips.cc/paper_files/paper/2024/hash/70d4ef44dc973586cfa3ea92b4868b72-Abstract-Conference.html)] [[CODE](https://github.com/songsang7/AltO)] [**`dep.`**] [**`oth.`**]
- Variational Flow Matching for Graph Generation. [[PUB](https://papers.nips.cc/paper_files/paper/2024/hash/15b780350b302a1bf9a3bd273f5c15a4-Abstract-Conference.html)]

### ICML
- Bipartite Matching in Massive Graphs: A Tight Analysis of EDCS. [[PUB](https://proceedings.mlr.press/v235/azarmehr24a.html)] [[CODE](https://github.com/mohammadroghani/Tight-Analysis-of-EDCS)]
- Effective Federated Graph Matching. [[PUB](https://proceedings.mlr.press/v235/zhou24v.html)] [**`oth.`**]
- Graph Distillation with Eigenbasis Matching. [[PUB](https://proceedings.mlr.press/v235/liu24d.html)] [[CODE](https://github.com/liuyang-tian/GDEM)] [**`data.`**] [**`dep.`**]
- Lie Neurons: Adjoint-Equivariant Neural Networks for Semisimple Lie Algebras. [[PUB](https://proceedings.mlr.press/v235/lin24aa.html)] [[CODE](https://github.com/umich-curly/lieneurons)] [**`pc.`**] [**`dep.`**] [**`oth.`**]
- Navigating Complexity: Toward Lossless Graph Condensation via Expanding Window Matching. [[PUB](https://proceedings.mlr.press/v235/zhang24cg.html)] [[CODE](https://github.com/NUS-HPC-AI-Lab/GEOM)] [**`data.`**] [**`dep.`**]
- Neuroexplicit Diffusion Models for Inpainting of Optical Flow Fields. [[PUB](https://proceedings.mlr.press/v235/fischer24b.html)]
- PointMC: Multi-instance Point Cloud Registration based on Maximal Cliques. [[PUB](https://proceedings.mlr.press/v235/wu24k.html)] [**`pc.`**]
- QBMK: Quantum-based Matching Kernels for Un-attributed Graphs. [[PUB](https://proceedings.mlr.press/v235/bai24a.html)] [**`dep.`**]
- Robust Graph Matching when Nodes are Corrupt. [[PUB](https://proceedings.mlr.press/v235/ameen24a.html)] [**`oth.`**]
- Sparse-to-dense Multimodal Image Registration via Multi-Task Learning. [[PUB](https://proceedings.mlr.press/v235/zhang24ar.html)]
- Stereo Risk: A Continuous Modeling Approach to Stereo Matching. [[PUB](https://proceedings.mlr.press/v235/liu24af.html)] [[CODE](https://github.com/Visual-and-Spatial-AI-Lab/vsg.github.io)] [**`data.`**] [**`dep.`**] [**`oth.`**]

### ICLR
- A Plug-and-Play Image Registration Network. [[PUB](https://openreview.net/forum?id=DGez4B2a6Y)]
- DeepSPF: Spherical SO(3)-Equivariant Patches for Scan-to-CAD Estimation. [[PUB](https://openreview.net/pdf?id=Dnc3paMqDE)] [**`pc.`**] [**`dep.`**]
- Exploring the Common Appearance-Boundary Adaptation for Nighttime Optical Flow. [[PUB](https://openreview.net/forum?id=776lhoaulC)] [**`oth.`**]
- FLATTEN: optical FLow-guided ATTENtion for consistent text-to-video editing. [[PUB](https://openreview.net/forum?id=JgqftqZQZ7)]
- FreeReg: Image-to-Point Cloud Registration Leveraging Pretrained Diffusion Models and Monocular Depth Estimators. [[PUB](https://openreview.net/forum?id=BPb5AhT2Vf)]
- GIM: Learning Generalizable Image Matcher From Internet Videos. [[PUB](https://openreview.net/forum?id=NYN1b8GRGS)]
- M3C: A Framework towards Convergent, Flexible, and Unsupervised Learning of Mixture Graph Matching and Clustering. [[PUB](https://openreview.net/pdf?id=AXC9KydyZq)] [**`dep.`**] [**`oth.`**]
- Matcher: Segment Anything with One Shot Using All-Purpose Feature Matching. [[PUB](https://openreview.net/pdf?id=yzRXdhk2he)] [[CODE](https://github.com/aim-uofa/Matcher)] [**`dep.`**]
- Neural SDF Flow for 3D Reconstruction of Dynamic Scenes. [[PUB](https://openreview.net/pdf?id=rzF0R6GOd4)] [[CODE](https://github.com/wei-mao-2019/SDFFlow.git)] [**`pc.`**] [**`oth.`**]
- PanoDiffusion: 360-degree Panorama Outpainting via Diffusion. [[PUB](https://openreview.net/pdf?id=ZNzDXDFZ0B)] [**`nat.`**] [**`pc.`**] [**`dep.`**] [**`oth.`**]
- Semantic Flow: Learning Semantic Fields of Dynamic Scenes from Monocular Videos. [[PUB](https://openreview.net/pdf?id=A2mRcRyGdl)] [[CODE](https://github.com/tianfr/Semantic-Flow/)]
- ZeroFlow: Scalable Scene Flow via Distillation. [[PUB](https://openreview.net/pdf?id=FRCHDhbxZF)] [[CODE](https://github.com/kylevedder/zeroflow)] [**`pc.`**] [**`dep.`**] [**`oth.`**]

### AAAI
- Any-Stereo: Arbitrary Scale Disparity Estimation for Iterative Stereo Matching. [[PUB](https://doi.org/10.1609/aaai.v38i4.28119)] [[CODE](https://github.com/Zhaohuai-L/Any-Stereo)] [**`oth.`**]
- CEDFlow: Latent Contour Enhancement for Dark Optical Flow Estimation. [[PUB](https://doi.org/10.1609/aaai.v38i7.28627)] [**`oth.`**]
- CLIM: Contrastive Language-Image Mosaic for Region Representation. [[PUB](https://doi.org/10.1609/aaai.v38i6.28428)] [[CODE](https://github.com/wusize/CLIM)] [**`oth.`**]
- Context-Aware Iteration Policy Network for Efficient Optical Flow Estimation. [[PUB](https://doi.org/10.1609/aaai.v38i2.27893)]
- Correlation Matching Transformation Transformers for UHD Image Restoration. [[PUB](https://doi.org/10.1609/aaai.v38i6.28341)] [[CODE](https://github.com/supersupercong/UHDformer)]
- Discrete Cycle-Consistency Based Unsupervised Deep Graph Matching. [[PUB](https://doi.org/10.1609/aaai.v38i6.28332)] [**`dep.`**] [**`oth.`**]
- Feature Distribution Matching by Optimal Transport for Effective and Robust Coreset Selection. [[PUB](https://doi.org/10.1609/aaai.v38i8.28771)] [[CODE](https://github.com/successhaha/FDMat)] [**`data.`**] [**`dep.`**]
- HORIZON: High-Resolution Semantically Controlled Panorama Synthesis. [[PUB](https://doi.org/10.1609/aaai.v38i6.28463)] [**`medi.`**] [**`data.`**] [**`oth.`**]
- Identification of Necessary Semantic Undertakers in the Causal View for Image-Text Matching. [[PUB](https://doi.org/10.1609/aaai.v38i7.28538)] [**`data.`**]
- IINet: Implicit Intra-inter Information Fusion for Real-Time Stereo Matching. [[PUB](https://doi.org/10.1609/aaai.v38i4.28107)] [[CODE](https://github.com/blindwatch/IINet)] [**`dep.`**] [**`oth.`**]
- MatchDet: A Collaborative Framework for Image Matching and Object Detection. [[PUB](https://doi.org/10.1609/aaai.v38i3.28066)]
- Modeling Stereo-Confidence out of the End-to-End Stereo-Matching Network via Disparity Plane Sweep. [[PUB](https://doi.org/10.1609/aaai.v38i4.28071)] [**`dep.`**]
- Offline and Online Optical Flow Enhancement for Deep Video Compression. [[PUB](https://doi.org/10.1609/aaai.v38i6.28317)]
- On Partial Optimal Transport: Revising the Infeasibility of Sinkhorn and Efficient Gradient Methods. [[PUB](https://doi.org/10.1609/aaai.v38i8.28648)] [[CODE](https://github.com/joshnguyen99/partialot)]
- Optical Flow for Spike Camera with Hierarchical Spatial-Temporal Spike Fusion. [[PUB](https://doi.org/10.1609/aaai.v38i7.28581)] [[CODE](https://github.com/ruizhao26/HiST-SFlow)] [**`oth.`**]
- Optimizing ADMM and Over-Relaxed ADMM Parameters for Linear Quadratic Problems. [[PUB](https://doi.org/10.1609/aaai.v38i8.28651)] [**`medi.`**] [**`data.`**]
- Parameterization of (Partial) Maximum Satisfiability above Matching in a Variable-Clause Graph. [[PUB](https://doi.org/10.1609/aaai.v38i8.28628)]
- PosDiffNet: Positional Neural Diffusion for Point Cloud Registration in a Large Field of View with Perturbations. [[PUB](https://doi.org/10.1609/aaai.v38i1.27775)] [[CODE](https://github.com/AI-IT-AVs/PosDiffNet)] [**`pc.`**]
- Recurrent Partial Kernel Network for Efficient Optical Flow Estimation. [[PUB](https://doi.org/10.1609/aaai.v38i5.28224)]
- ResMatch: Residual Attention Learning for Feature Matching. [[PUB](https://doi.org/10.1609/aaai.v38i2.27915)] [[CODE](https://github.com/ACuOoOoO/ResMatch)] [**`dep.`**]
- SAMFlow: Eliminating Any Fragmentation in Optical Flow with Segment Anything Model. [[PUB](https://doi.org/10.1609/aaai.v38i7.28603)]
- SAT-Based Algorithms for Regular Graph Pattern Matching. [[PUB](https://doi.org/10.1609/aaai.v38i8.28653)] [**`data.`**] [**`oth.`**]
- Scene Flow Prior Based Point Cloud Completion with Masked Transformer (Student Abstract). [[PUB](https://doi.org/10.1609/aaai.v38i21.30434)] [**`pc.`**] [**`dep.`**] [**`oth.`**]
- SPEAL: Skeletal Prior Embedded Attention Learning for Cross-Source Point Cloud Registration. [[PUB](https://doi.org/10.1609/aaai.v38i6.28446)] [**`pc.`**]
- Stitching Segments and Sentences towards Generalization in Video-Text Pre-training. [[PUB](https://doi.org/10.1609/aaai.v38i5.28202)] [**`oth.`**]
- SuperJunction: Learning-Based Junction Detection for Retinal Image Registration. [[PUB](https://doi.org/10.1609/aaai.v38i1.27782)] [[CODE](https://github.com/samjcheng/SuperJunction)]
- Test-Time Adaptation via Style and Structure Guidance for Histological Image Registration. [[PUB](https://doi.org/10.1609/aaai.v38i7.28601)]
- Towards Robust Image Stitching: An Adaptive Resistance Learning against Compatible Attacks. [[PUB](https://doi.org/10.1609/aaai.v38i3.28036)] [[CODE](https://github.com/Jzy2017/TRIS)]

### IJCAI
- A Comprehensive Survey and Taxonomy on Point Cloud Registration Based on Deep Learning. [[PUB](https://www.ijcai.org/proceedings/2024/922)] [[CODE](https://github.com/yxzhang15/PCR)]
- A New Guaranteed Outlier Removal Method Based on Plane Constraints for Large-Scale LiDAR Point Cloud Registration. [[PUB](https://www.ijcai.org/proceedings/2024/759)]
- Contrastive General Graph Matching with Adaptive Augmentation Sampling. [[PUB](https://doi.org/10.24963/ijcai.2024/412)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Modeling Selective Feature Attention for Lightweight Text Matching. [[PUB](https://doi.org/10.24963/ijcai.2024/732)] [**`dep.`**]
- Probabilistic Feature Matching for Fast Scalable Visual Prompting. [[PUB](https://doi.org/10.24963/ijcai.2024/1000)] [**`dep.`**]

### TPAMI
- Accurate and Efficient Stereo Matching via Attention Concatenation Volume. [[PUB](https://doi.org/10.1109/TPAMI.2023.3335480)] [[CODE](https://github.com/gangweix/acvnet)] [**`oth.`**]
- Cost Function Unrolling in Unsupervised Optical Flow. [[PUB](https://doi.org/10.1109/TPAMI.2023.3327156)]
- Deep Scene Flow Learning: From 2D Images to 3D Point Clouds. [[PUB](https://doi.org/10.1109/TPAMI.2023.3319448)] [**`pc.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Dense Continuous-Time Optical Flow From Event Cameras. [[PUB](https://doi.org/10.1109/TPAMI.2024.3361671)]
- Efficient and Robust Point Cloud Registration via Heuristics-Guided Parameter Search. [[PUB](https://doi.org/10.1109/TPAMI.2024.3387553)] [**`pc.`**]
- Exploiting Optical Flow Guidance for Transformer-Based Video Inpainting. [[PUB](https://doi.org/10.1109/TPAMI.2024.3361010)]
- FeatAug-DETR: Enriching One-to-Many Matching for DETRs With Feature Augmentation. [[PUB](https://doi.org/10.1109/TPAMI.2024.3381961)] [[CODE](https://github.com/rongyaofang/feataug-detr)] [**`dep.`**]
- Learnable Graph Matching: A Practical Paradigm for Data Association. [[PUB](https://doi.org/10.1109/TPAMI.2024.3362401)] [[CODE](https://github.com/jiaweihe1996/GMTracker)] [**`pc.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Learning Optical Flow and Scene Flow With Bidirectional Camera-LiDAR Fusion. [[PUB](https://doi.org/10.1109/TPAMI.2023.3330866)]
- MAC: Maximal Cliques for 3D Registration. [[PUB](https://doi.org/10.1109/TPAMI.2024.3442911)]
- Match Normalization: Learning-Based Point Cloud Registration for 6D Object Pose Estimation in the Real World. [[PUB](https://doi.org/10.1109/TPAMI.2024.3355198)]
- Mutual Voting for Ranking 3D Correspondences. [[PUB](https://doi.org/10.1109/TPAMI.2023.3268297)] [**`pc.`**]
- NCMNet: Neighbor Consistency Mining Network for Two-View Correspondence Pruning. [[PUB](https://doi.org/10.1109/TPAMI.2024.3462453)] [**`rs.`**] [**`pc.`**]
- Optical Flow as Spatial-Temporal Attention Learners. [[PUB](https://doi.org/10.1109/TPAMI.2024.3463648)]
- PERF: Panoramic Neural Radiance Field From a Single Panorama. [[PUB](https://doi.org/10.1109/TPAMI.2024.3387307)] [[CODE](https://github.com/perf-project/PeRF)] [**`nat.`**] [**`pc.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Reusable Architecture Growth for Continual Stereo Matching. [[PUB](https://doi.org/10.1109/TPAMI.2024.3378884)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- RIGA: Rotation-Invariant and Globally-Aware Descriptors for Point Cloud Registration. [[PUB](https://doi.org/10.1109/TPAMI.2023.3349199)] [**`pc.`**]
- Secrets of Event-Based Optical Flow, Depth and Ego-Motion Estimation by Contrast Maximization. [[PUB](https://doi.org/10.1109/TPAMI.2024.3396116)]
- Self-Supervised 3D Scene Flow Estimation and Motion Prediction Using Local Rigidity Prior. [[PUB](https://doi.org/10.1109/TPAMI.2024.3401029)] [[CODE](https://github.com/l1bra1/rigidflow)] [**`pc.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Self-Training Boosted Multi-Factor Matching Network for Composed Image Retrieval. [[PUB](https://doi.org/10.1109/TPAMI.2023.3346434)]
- Transformation Decoupling Strategy Based on Screw Theory for Deterministic Point Cloud Registration With Gravity Prior. [[PUB](https://doi.org/10.1109/TPAMI.2024.3442234)] [**`pc.`**]
- U-Match: Exploring Hierarchy-Aware Local Context for Two-View Correspondence Learning. [[PUB](https://doi.org/10.1109/TPAMI.2024.3447048)] [**`pc.`**] [**`oth.`**]

### IJCV
- A Deep Learning Framework for Infrared and Visible Image Fusion Without Strict Registration. [[PUB](https://doi.org/10.1007/s11263-023-01948-x)] [**`dep.`**]
- Coatrsnet: Fully Exploiting Convolution and Attention for Stereo Matching by Region Separation. [[PUB](https://doi.org/10.1007/s11263-023-01872-0)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Ensemble Quadratic Assignment Network for Graph Matching. [[PUB](https://doi.org/10.1007/s11263-024-02040-8)] [**`dep.`**] [**`oth.`**]
- Exploring the Usage of Pre-trained Features for Stereo Matching. [[PUB](https://doi.org/10.1007/s11263-024-02090-y)] [**`dep.`**] [**`oth.`**]
- Few-Shot Stereo Matching with High Domain Adaptability Based on Adaptive Recursive Network. [[PUB](https://doi.org/10.1007/s11263-023-01953-0)] [**`dep.`**] [**`oth.`**]
- FlowNAS: Neural Architecture Search for Optical Flow Estimation. [[PUB](https://doi.org/10.1007/s11263-023-01920-9)] [[CODE](https://github.com/VDIGPKU/FlowNAS)] [**`oth.`**]
- GyroFlow+: Gyroscope-Guided Unsupervised Deep Homography and Optical Flow Learning. [[PUB](https://doi.org/10.1007/s11263-023-01978-5)] [[CODE](https://github.com/lhaippp/GyroFlowPlus)]
- On Finite Difference Jacobian Computation in Deformable Image Registration. [[PUB](https://doi.org/10.1007/s11263-024-02047-1)] [[CODE](https://github.com/yihao6/digital_diffeomorphism)]
- Open-Vocabulary Animal Keypoint Detection with Semantic-Feature Matching. [[PUB](https://doi.org/10.1007/s11263-024-02126-3)] [[CODE](https://github.com/zhanghao5201/KDSM)]
- RMS-FlowNet++: Efficient and Robust Multi-scale Scene Flow Estimation for Large-Scale Point Clouds. [[PUB](https://doi.org/10.1007/s11263-024-02093-9)] [**`pc.`**] [**`dep.`**] [**`oth.`**]
- Semantic-Aligned Matching for Enhanced DETR Convergence and Multi-Scale Feature Fusion. [[PUB](https://doi.org/10.1007/s11263-024-02005-x)] [[CODE](https://github.com/ZhangGongjie/SAM-DETR)] [**`dep.`**]
- SplatFlow: Learning Multi-frame Optical Flow via Splatting. [[PUB](https://doi.org/10.1007/s11263-024-01993-0)] [[CODE](https://github.com/wwsource/SplatFlow)]

### TMI
- 3D/2D Vessel Registration Based on Monte Carlo Tree Search and Manifold Regularization. [[PUB](https://doi.org/10.1109/TMI.2023.3347896)]
- A Fully Differentiable Framework for 2D/3D Registration and the Projective Spatial Transformers. [[PUB](https://doi.org/10.1109/TMI.2023.3299588)] [[CODE](https://github.com/gaocong13/Projective-Spatial-Transformers)]
- A Multi-Scale Fusion and Transformer Based Registration Guided Speckle Noise Reduction for OCT Images. [[PUB](https://doi.org/10.1109/TMI.2023.3309813)]
- An Energy Matching Vessel Segmentation Framework in 3-D Medical Images. [[PUB](https://doi.org/10.1109/TMI.2023.3339204)]
- Attention-Aware Non-Rigid Image Registration for Accelerated MR Imaging. [[PUB](https://doi.org/10.1109/TMI.2024.3385024)] [[CODE](https://github.com/lab-midas/GMARAFT)]
- Deep Learning for Retrospective Motion Correction in MRI: A Comprehensive Review. [[PUB](https://doi.org/10.1109/TMI.2023.3323215)]
- GroupMorph: Medical Image Registration via Grouping Network With Contextual Fusion. [[PUB](https://doi.org/10.1109/TMI.2024.3400603)] [[CODE](https://github.com/TVayne/GroupMorph)]
- Multitask Weakly Supervised Generative Network for MR-US Registration. [[PUB](https://doi.org/10.1109/TMI.2024.3400899)]
- OIF-Net: An Optical Flow Registration-Based PET/MR Cross-Modal Interactive Fusion Network for Low-Count Brain PET Image Denoising. [[PUB](https://doi.org/10.1109/TMI.2023.3342809)]
- Optical Flow-Guided Cine MRI Segmentation With Learned Corrections. [[PUB](https://doi.org/10.1109/TMI.2023.3325766)]
- Prototype Correlation Matching and Class- Relation Reasoning for Few-Shot Medical Image Segmentation. [[PUB](https://doi.org/10.1109/TMI.2024.3412420)] [**`medi.`**]
- Recursive Deformable Pyramid Network for Unsupervised Medical Image Registration. [[PUB](https://doi.org/10.1109/TMI.2024.3362968)] [[CODE](https://github.com/ZAX130/RDP)]
- Robust Deformable Image Registration Using Cycle-Consistent Implicit Representations. [[PUB](https://doi.org/10.1109/TMI.2023.3321425)]
- TransMatch: A Transformer-Based Multilevel Dual-Stream Feature Matching Network for Unsupervised Deformable Image Registration. [[PUB](https://doi.org/10.1109/TMI.2023.3288136)]
- Unsupervised Fusion of Misaligned PAT and MRI Images via Mutually Reinforcing Cross-Modality Image Generation and Registration. [[PUB](https://doi.org/10.1109/TMI.2023.3347511)]

### MIA
- Automatic registration with continuous pose updates for marker-less surgical navigation in spine surgery. [[PUB](https://doi.org/10.1016/j.media.2023.103027)]
- Classification, registration and segmentation of ear canal impressions using convolutional neural networks. [[PUB](https://doi.org/10.1016/j.media.2024.103152)]
- CMAN: Cascaded Multi-scale Spatial Channel Attention-guided Network for large 3D deformable registration of liver CT images. [[PUB](https://doi.org/10.1016/j.media.2024.103212)] [[CODE](https://github.com/LocPham263/CMAN.git)]
- Comparing regularized Kelvinlet functions and the finite element method for registration of medical images to sparse organ data. [[PUB](https://doi.org/10.1016/j.media.2024.103221)]
- Fully automatic integration of dental CBCT images and full-arch intraoral impressions with stitching error correction via individual tooth segmentation and identification. [[PUB](https://doi.org/10.1016/j.media.2024.103096)]
- JOSA: Joint surface-based registration and atlas construction of brain geometry and function. [[PUB](https://doi.org/10.1016/j.media.2024.103292)]
- Longitudinally consistent registration and parcellation of cortical surfaces using semi-supervised learning. [[PUB](https://doi.org/10.1016/j.media.2024.103193)]
- Medical image registration via neural fields. [[PUB](https://doi.org/10.1016/j.media.2024.103249)]
- Neural deformation fields for template-based reconstruction of cortical surfaces from MRI. [[PUB](https://doi.org/10.1016/j.media.2024.103093)]
- Placental vessel segmentation and registration in fetoscopy: Literature review and MICCAI FetReg2021 challenge findings. [[PUB](https://doi.org/10.1016/j.media.2023.103066)]
- Privacy preserving image registration. [[PUB](https://doi.org/10.1016/j.media.2024.103129)]
- PRSCS-Net: Progressive 3D/2D rigid Registration network with the guidance of Single-view Cycle Synthesis. [[PUB](https://doi.org/10.1016/j.media.2024.103283)]
- Residual Aligner-based Network (RAN): Motion-separable structure for coarse-to-fine discontinuous deformable registration. [[PUB](https://doi.org/10.1016/j.media.2023.103038)] [[CODE](https://github.com/jianqingzheng/res_aligner_net)] [**`medi.`**]
- Retinal image registration method for myopia development. [[PUB](https://doi.org/10.1016/j.media.2024.103242)] [**`data.`**]
- SUGAR: Spherical ultrafast graph attention framework for cortical surface registration. [[PUB](https://doi.org/10.1016/j.media.2024.103122)]
- TAI-GAN: A Temporally and Anatomically Informed Generative Adversarial Network for early-to-late frame conversion in dynamic cardiac PET inter-frame motion correction. [[PUB](https://doi.org/10.1016/j.media.2024.103190)]
- The ACROBAT 2022 challenge: Automatic registration of breast cancer tissue. [[PUB](https://doi.org/10.1016/j.media.2024.103257)]

### MICCAI
- Biomechanics-Informed Non-rigid Medical Image Registration and its Inverse Material Property Estimation with Linear and Nonlinear Elasticity. [[PUB](https://doi.org/10.1007/978-3-031-72069-7_53)]
- Data-Driven Tissue- and Subject-Specific Elastic Regularization for Medical Image Registration. [[PUB](https://doi.org/10.1007/978-3-031-72069-7_54)] [**`medi.`**]
- Deep-Learning-Based Groupwise Registration for Motion Correction of Cardiac T1 Mapping. [[PUB](https://doi.org/10.1007/978-3-031-72069-7_55)]
- Deformation-Aware Segmentation Network Robust to Motion Artifacts for Brain Tissue Segmentation using Disentanglement Learning. [[PUB](https://doi.org/10.1007/978-3-031-72114-4_21)] [[CODE](https://github.com/SunYJ-hxppy/Multi-Net)] [**`medi.`**] [**`data.`**] [**`dep.`**]
- Differentiable Score-Based Likelihoods: Learning CT Motion Compensation From Clean Images. [[PUB](https://doi.org/10.1007/978-3-031-72104-5_25)] [[CODE](https://github.com/mareikethies/moco_diff_likelihood)] [**`medi.`**]
- DiffuseReg: Denoising Diffusion Model for Obtaining Deformation Fields in Unsupervised Deformable Image Registration. [[PUB](https://doi.org/10.1007/978-3-031-72069-7_56)]
- DINO-Reg: General Purpose Image Encoder for Training-Free Multi-modal Deformable Medical Image Registration. [[PUB](https://doi.org/10.1007/978-3-031-72069-7_57)] [**`medi.`**]
- Eddeep: Fast eddy-current distortion correction for diffusion MRI with deep learning. [[PUB](https://doi.org/10.1007/978-3-031-72069-7_15)] [[CODE](https://papers.miccai.org/miccai-2024/github.com/CIG-UCL/eddeep)] [**`medi.`**] [**`data.`**] [**`dep.`**]
- Epicardium Prompt-Guided Real-Time Cardiac Ultrasound Frame-to-Volume Registration. [[PUB](https://doi.org/10.1007/978-3-031-72069-7_58)]
- Explanation-driven Cyclic Learning for High-Quality Brain MRI Reconstruction from Unknown Degradation. [[PUB](https://doi.org/10.1007/978-3-031-72104-5_31)] [**`medi.`**] [**`dep.`**]
- Fetal MRI Reconstruction by Global Diffusion and Consistent Implicit Representation. [[PUB](https://doi.org/10.1007/978-3-031-72104-5_32)] [**`medi.`**] [**`pc.`**] [**`dep.`**]
- GMM-CoRegNet: A Multimodal Groupwise Registration Framework Based on Gaussian Mixture Model. [[PUB](https://doi.org/10.1007/978-3-031-72069-7_59)] [**`medi.`**]
- Groupwise Deformable Registration of Diffusion Tensor Cardiovascular Magnetic Resonance: Disentangling Diffusion Contrast, Respiratory and Cardiac Motions. [[PUB](https://doi.org/10.1007/978-3-031-72069-7_60)] [[CODE](https://github.com/ayanglab/DTCMR-Reg)] [**`medi.`**]
- Heteroscedastic Uncertainty Estimation Framework for Unsupervised Registration. [[PUB](https://doi.org/10.1007/978-3-031-72069-7_61)]
- Hierarchical Symmetric Normalization Registration Using Deformation-Inverse Network. [[PUB](https://doi.org/10.1007/978-3-031-72069-7_62)] [**`medi.`**]
- IM-MoCo: Self-supervised MRI Motion Correction Using Motion-Guided Implicit Neural Representations. [[PUB](https://doi.org/10.1007/978-3-031-72104-5_37)]
- Intraoperative Registration by Cross-Modal Inverse Neural Rendering. [[PUB](https://doi.org/10.1007/978-3-031-72089-5_30)] [**`medi.`**]
- Keypoint Matching for Instrument-Free 3D Registration in Video-Based Surgical Navigation. [[PUB](https://doi.org/10.1007/978-3-031-72089-5_32)]
- LIBR+: Improving Intraoperative Liver Registration by Learning the Residual of Biomechanics-Based Deformable Registration. [[PUB](https://doi.org/10.1007/978-3-031-72089-5_34)]
- MemWarp: Discontinuity-Preserving Cardiac Registration with Memorized Anatomical Filters. [[PUB](https://doi.org/10.1007/978-3-031-72384-1_63)] [[CODE](https://github.com/tinymilky/Mem-Warp)]
- Misjudging the Machine: Gaze May Forecast Human-Machine Team Performance in Surgery. [[PUB](https://doi.org/10.1007/978-3-031-72089-5_38)] [**`medi.`**] [**`pc.`**]
- MoCo-Diff: Adaptive Conditional Prior on Diffusion Network for MRI Motion Correction. [[PUB](https://doi.org/10.1007/978-3-031-72089-5_39)] [**`medi.`**]
- mQSM: Multitask Learning-based Quantitative Susceptibility Mapping for Iron Analysis in Brain. [[PUB](https://doi.org/10.1007/978-3-031-72069-7_31)] [[CODE](https://github.com/TyrionJ/mQSM)] [**`medi.`**] [**`dep.`**]
- Noise Removed Inconsistency Activation Map for Unsupervised Registration of Brain Tumor MRI Between Pre-operative and Follow-Up Phases. [[PUB](https://doi.org/10.1007/978-3-031-72069-7_64)] [**`medi.`**]
- On-the-Fly Guidance Training for Medical Image Registration. [[PUB](https://doi.org/10.1007/978-3-031-72069-7_65)] [[CODE](https://github.com/cilix-ai/on-the-fly-guidance)]
- One Registration is Worth Two Segmentations. [[PUB](https://doi.org/10.1007/978-3-031-72390-2_62)] [**`medi.`**]
- Physics-Informed Deep Learning for Motion-Corrected Reconstruction of Quantitative Brain MRI. [[PUB](https://doi.org/10.1007/978-3-031-72104-5_54)] [[CODE](https://github.com/compai-lab/2024-miccai-eichhorn)] [**`medi.`**] [**`dep.`**]
- Pose-GuideNet: Automatic Scanning Guidance for Fetal Head Ultrasound from Pose Estimation. [[PUB](https://doi.org/10.1007/978-3-031-72083-3_65)] [**`medi.`**] [**`pc.`**]
- PULPo: Probabilistic Unsupervised Laplacian Pyramid Registration. [[PUB](https://doi.org/10.1007/978-3-031-72069-7_67)] [**`medi.`**]
- Seeing the Invisible: On Aortic Valve Reconstruction in Non-Contrast CT. [[PUB](https://doi.org/10.1007/978-3-031-72114-4_55)] [**`medi.`**] [**`data.`**] [**`dep.`**]
- Self-Paced Sample Selection for Barely-Supervised Medical Image Segmentation. [[PUB](https://doi.org/10.1007/978-3-031-72114-4_56)] [[CODE](https://github.com/suuujm/spss)] [**`medi.`**] [**`data.`**]
- Stochastic Anomaly Simulation for Maxilla Completion from Cone-Beam Computed Tomography. [[PUB](https://doi.org/10.1007/978-3-031-72111-3_63)] [[CODE](https://github.com/Code-11342/SAS-Restorer.git)] [**`medi.`**]
- TLRN: Temporal Latent Residual Networks for Large Deformation Image Registration. [[PUB](https://doi.org/10.1007/978-3-031-72069-7_68)] [[CODE](https://github.com/nellie689/TLRN)]
- Toward Universal Medical Image Registration via Sharpness-Aware Meta-Continual Learning. [[PUB](https://doi.org/10.1007/978-3-031-72069-7_69)] [[CODE](https://github.com/xzluo97/Continual-Reg)]
- uniGradICON: A Foundation Model for Medical Image Registration. [[PUB](https://doi.org/10.1007/978-3-031-72069-7_70)]
- Visual-Textual Matching Attention for Lesion Segmentation in Chest Images. [[PUB](https://doi.org/10.1007/978-3-031-72114-4_67)] [**`medi.`**]
- WiNet: Wavelet-Based Incremental Learning for Efficient Medical Image Registration. [[PUB](https://doi.org/10.1007/978-3-031-72069-7_71)] [**`medi.`**]

### JBHI
- Framework for Deep Learning Based Multi-Modality Image Registration of Snapshot and Pathology Images. [[PUB](https://doi.org/10.1109/JBHI.2024.3444908)]
- Local Contractive Registration With Biomechanical Model: Assessing Microwave Ablation After Compensation for Tissue Shrinkage. [[PUB](https://doi.org/10.1109/JBHI.2023.3318893)] [**`medi.`**]
- MSGM: An Advanced Deep Multi-Size Guiding Matching Network for Whole Slide Histopathology Images Addressing Staining Variation and Low Visibility Challenges. [[PUB](https://doi.org/10.1109/JBHI.2024.3417937)]
- RClaNet: An Explainable Alzheimer&apos;s Disease Diagnosis Framework by Joint Registration and Classification. [[PUB](https://doi.org/10.1109/JBHI.2023.3337942)]
- RegFSC-Net: Medical Image Registration via Fourier Transform With Spatial Reorganization and Channel Refinement Network. [[PUB](https://doi.org/10.1109/JBHI.2024.3376334)]
- Structure-Aware Registration Network for Liver DCE-CT Images. [[PUB](https://doi.org/10.1109/JBHI.2024.3350166)]
- UWAFA-GAN: Ultra-Wide-Angle Fluorescein Angiography Transformation via Multi-Scale Generation and Registration Enhancement. [[PUB](https://doi.org/10.1109/JBHI.2024.3394597)]

### MM
- 3DPCP-Net: A Lightweight Progressive 3D Correspondence Pruning Network for Accurate and Efficient Point Cloud Registration. [[PUB](https://doi.org/10.1145/3664647.3681320)] [[CODE](https://github.com/jtw220/3DPCP-Net)]
- A Multi-scale Feature Learning Network with Optical Flow Correction for Micro- and Macro-expression Spotting. [[PUB](https://doi.org/10.1145/3664647.3689143)] [[CODE](https://github.com/zzy188zzy/megc_spotting_code)]
- Bridging the Modality Gap: Dimension Information Alignment and Sparse Spatial Constraint for Image-Text Matching. [[PUB](https://doi.org/10.1145/3664647.3681424)]
- DiffGlue: Diffusion-Aided Image Feature Matching. [[PUB](https://doi.org/10.1145/3664647.3681069)] [[CODE](https://github.com/SuhZhang/DiffGlue)]
- Document Registration: Towards Automated Labeling of Pixel-Level Alignment Between Warped-Flat Documents. [[PUB](https://doi.org/10.1145/3664647.3681548)]
- Eglcr: Edge Structure Guidance and Scale Adaptive Attention for Iterative Stereo Matching. [[PUB](https://doi.org/10.1145/3664647.3681372)] [[CODE](https://github.com/kangarooCV/Eglcr)] [**`dep.`**] [**`oth.`**]
- Exploring Matching Rates: From Keypoint Selection to Camera Relocalization. [[PUB](https://doi.org/10.1145/3664647.3681628)] [[CODE](https://github.com/DUT-ICCD/KP-Guided-Reloc)] [**`dep.`**]
- FacialFlowNet: Advancing Facial Optical Flow Estimation with a Diverse Dataset and a Decomposed Model. [[PUB](https://doi.org/10.1145/3664647.3680921)]
- Hybrid Cost Volume for Memory-Efficient Optical Flow. [[PUB](https://doi.org/10.1145/3664647.3680643)] [[CODE](https://github.com/gangweiX/HCVFlow)] [**`oth.`**]
- Interpretable Matching of Optical-SAR Image via Dynamically Conditioned Diffusion Models. [[PUB](https://doi.org/10.1145/3664647.3681700)]
- Micro-Expression Spotting Based on Optical Flow Feature with Boundary Calibration. [[PUB](https://doi.org/10.1145/3664647.3689142)]
- OmniStitch: Depth-Aware Stitching Framework for Omnidirectional Vision with Multiple Cameras. [[PUB](https://doi.org/10.1145/3664647.3681208)] [[CODE](https://github.com/tngh5004/Omnistitch)]
- Optical Flow-Guided 6DoF Object Pose Tracking with an Event Camera. [[PUB](https://doi.org/10.1145/3664647.3680992)] [**`oth.`**]
- PRISM: PRogressive dependency maxImization for Scale-invariant image Matching. [[PUB](https://doi.org/10.1145/3664647.3681209)] [[CODE](https://github.com/Master-cai/PRISM)] [**`oth.`**]
- Semantics-Aware Image Aesthetics Assessment using Tag Matching and Contrastive Ranking. [[PUB](https://doi.org/10.1145/3664647.3680972)] [[CODE](https://github.com/yzc-ippl/TMCR)] [**`data.`**]
- Serial Section Microscopy Image Inpainting Guided by Axial Optical Flow. [[PUB](https://doi.org/10.1145/3664647.3681023)] [[CODE](https://github.com/chengyr1999/FlowInpaint/)]
- ShiftMorph: A Fast and Robust Convolutional Neural Network for 3D Deformable Medical Image Registration. [[PUB](https://doi.org/10.1145/3664647.3680828)]
- Text-Region Matching for Multi-Label Image Recognition with Missing Labels. [[PUB](https://doi.org/10.1145/3664647.3680815)]

### INFOCOM
- LoRaPCR: Long Range Point Cloud Registration through Multi-hop Relays in VANETs. [[PUB](https://doi.org/10.1109/INFOCOM52122.2024.10621158)] [**`pc.`**]
- Stitching the Spectrum: Semantic Spectrum Segmentation with Wideband Signal Stitching. [[PUB](https://doi.org/10.1109/INFOCOM52122.2024.10621332)] [[CODE](https://github.com/uvaydovd/spectrum_sensing_stitching)] [**`data.`**] [**`dep.`**] [**`oth.`**]

### MOBICOM
- Health-MR: A Mixed Reality-Based Patient Registration and Monitor Medical System. [[PUB](https://doi.org/10.1145/3636534.3696214)] [**`medi.`**]
- RECAP: 3D Traffic Reconstruction. [[PUB](https://doi.org/10.1145/3636534.3690691)] [**`pc.`**]

### NAACL
- ComCLIP: Training-Free Compositional Image and Text Matching. [[PUB](https://doi.org/10.18653/v1/2024.naacl-long.370)] [[CODE](https://github.com/eric-ai-lab/ComCLIP)] [**`dep.`**]
- DEMO: A Statistical Perspective for Efficient Image-Text Matching. [[PUB](https://doi.org/10.18653/v1/2024.naacl-long.21)]
- REMATCH: Robust and Efficient Matching of Local Knowledge Graphs to Improve Structural and Semantic Similarity. [[PUB](https://aclanthology.org/2024.findings-naacl.64/)] [[CODE](https://github.com/osome-iu/Rematch-RARE)] [**`data.`**]

### WWW
- Automating Website Registration for Studying GDPR Compliance. [[PUB](https://doi.org/10.1145/3589334.3645709)]
- Globally Interpretable Graph Learning via Distribution Matching. [[PUB](https://doi.org/10.1145/3589334.3645674)] [**`dep.`**]
- Matching Feature Separation Network for Domain Adaptation in Entity Matching. [[PUB](https://doi.org/10.1145/3589334.3645397)] [**`data.`**] [**`dep.`**]

### CCS
- Membership Inference Attacks against Vision Transformers: Mosaic MixUp Training to the Defense. [[PUB](https://doi.org/10.1145/3658644.3690268)] [**`data.`**] [**`dep.`**] [**`oth.`**]

### FOCS
- Fully Dynamic Matching and Ordered Ruzsa-Szemerédi Graphs. [[PUB](https://doi.org/10.1109/FOCS61266.2024.00027)]

### ICDE
- Large Subgraph Matching: A Comprehensive and Efficient Approach for Heterogeneous Graphs. [[PUB](https://doi.org/10.1109/ICDE60146.2024.00231)] [**`oth.`**]
- Matching Knowledge Graphs in Entity Embedding Spaces: An Experimental Study [Extended Abstract]. [[PUB](https://doi.org/10.1109/ICDE60146.2024.00502)] [**`data.`**] [**`dep.`**]
- NewSP: A New Search Process for Continuous Subgraph Matching over Dynamic Graphs. [[PUB](https://doi.org/10.1109/ICDE60146.2024.00257)] [**`oth.`**]
- Wings: Efficient Online Multiple Graph Pattern Matching. [[PUB](https://doi.org/10.1109/ICDE60146.2024.00260)]

### KDD
- Certified Robustness on Visual Graph Matching via Searching Optimal Smoothing Range. [[PUB](https://doi.org/10.1145/3637528.3671852)] [**`data.`**] [**`oth.`**]
- MGMatch: Fast Matchmaking with Nonlinear Objective and Constraints via Multimodal Deep Graph Learning. [[PUB](https://doi.org/10.1145/3637528.3671553)] [**`dep.`**]

### NDSS
- SigmaDiff: Semantics-Aware Deep Graph Matching for Pseudocode Diffing. [[PUB](https://www.ndss-symposium.org/ndss-paper/sigmadiff-semantics-aware-deep-graph-matching-for-pseudocode-diffing/)] [**`oth.`**]

### NSDI
- VILAM: Infrastructure-assisted 3D Visual Localization and Mapping for Autonomous Driving. [[PUB](https://www.usenix.org/conference/nsdi24/presentation/cui)] [**`pc.`**] [**`dep.`**]

### STOC
- A Flat Wall Theorem for Matching Minors in Bipartite Graphs. [[PUB](https://doi.org/10.1145/3618260.3649774)]
- Near-Optimal Dynamic Rounding of Fractional Matchings in Bipartite Graphs. [[PUB](https://doi.org/10.1145/3618260.3649648)]

### TC
- A GPU-Enabled Real-Time Framework for Compressing and Rendering Volumetric Videos. [[PUB](https://doi.org/10.1109/TC.2023.3343104)] [**`pc.`**]

### VLDB
- X-Blossom: Massive Parallelization of Graph Maximum Matching. [[PUB](https://www.vldb.org/pvldb/vol18/p3339-fan.pdf)]

## 2023

### CVPR
- 3D Registration with Maximal Cliques. [[PUB](https://doi.org/10.1109/CVPR52729.2023.01702)] [[CODE](https://github.com/zhangxy0517/3D-Registration-with-Maximal-Cliques)] [**`pc.`**]
- Adaptive Annealing for Robust Geometric Estimation. [[PUB](https://openaccess.thecvf.com/content/CVPR2023/html/Sidhartha_Adaptive_Annealing_for_Robust_Geometric_Estimation_CVPR_2023_paper.html)] [**`pc.`**]
- Adaptive Assignment for Geometry Aware Local Feature Matching. [[PUB](https://openaccess.thecvf.com/content/CVPR2023/html/Huang_Adaptive_Assignment_for_Geometry_Aware_Local_Feature_Matching_CVPR_2023_paper.html)] [[CODE](https://github.com/AbyssGaze/AdaMatcher)]
- Adaptive Spot-Guided Transformer for Consistent Local Feature Matching. [[PUB](https://openaccess.thecvf.com/content/CVPR2023/html/Yu_Adaptive_Spot-Guided_Transformer_for_Consistent_Local_Feature_Matching_CVPR_2023_paper.html)] [**`dep.`**]
- AnyFlow: Arbitrary Scale Optical Flow with Implicit Neural Representation. [[PUB](https://doi.org/10.1109/CVPR52729.2023.00528)]
- BUFFER: Balancing Accuracy, Efficiency, and Generalizability in Point Cloud Registration. [[PUB](https://doi.org/10.1109/CVPR52729.2023.00127)] [[CODE](https://github.com/aosheng1996/BUFFER)] [**`pc.`**]
- Conjugate Product Graphs for Globally Optimal 2D-3D Shape Matching. [[PUB](https://openaccess.thecvf.com/content/CVPR2023/html/Roetzer_Conjugate_Product_Graphs_for_Globally_Optimal_2D-3D_Shape_Matching_CVPR_2023_paper.html)] [[CODE](https://github.com/paul0noah/sm-2D3D)] [**`pc.`**]
- Correspondence Transformers With Asymmetric Feature Learning and Matching Flow Super-Resolution. [[PUB](https://openaccess.thecvf.com/content/CVPR2023/html/Sun_Correspondence_Transformers_With_Asymmetric_Feature_Learning_and_Matching_Flow_Super-Resolution_CVPR_2023_paper.html)] [[CODE](https://github.com/YXSUNMADMAX/ACTR)] [**`dep.`**]
- Deep Graph-based Spatial Consistency for Robust Non-rigid Point Cloud Registration. [[PUB](https://doi.org/10.1109/CVPR52729.2023.00522)] [[CODE](https://github.com/qinzheng93/GraphSCNet)] [**`pc.`**]
- Deep Learning of Partial Graph Matching via Differentiable Top-K. [[PUB](https://openaccess.thecvf.com/content/CVPR2023/html/Wang_Deep_Learning_of_Partial_Graph_Matching_via_Differentiable_Top-K_CVPR_2023_paper.html)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- DeepMapping2: Self-Supervised Large-Scale LiDAR Map Optimization. [[PUB](https://openaccess.thecvf.com/content/CVPR2023/html/Chen_DeepMapping2_Self-Supervised_Large-Scale_LiDAR_Map_Optimization_CVPR_2023_paper.html)] [[CODE](https://github.com/ai4ce/DeepMapping2)] [**`pc.`**] [**`dep.`**]
- Depth Estimation From Indoor Panoramas With Neural Scene Representation. [[PUB](https://openaccess.thecvf.com/content/CVPR2023/html/Chang_Depth_Estimation_From_Indoor_Panoramas_With_Neural_Scene_Representation_CVPR_2023_paper.html)] [[CODE](https://github.com/WJ-Chang-42/IndoorPanoDepth)] [**`oth.`**]
- DistractFlow: Improving Optical Flow Estimation via Realistic Distractions and Pseudo-Labeling. [[PUB](https://doi.org/10.1109/CVPR52729.2023.01316)]
- DKM: Dense Kernelized Feature Matching for Geometry Estimation. [[PUB](https://openaccess.thecvf.com/content/CVPR2023/html/Edstedt_DKM_Dense_Kernelized_Feature_Matching_for_Geometry_Estimation_CVPR_2023_paper.html)] [[CODE](https://github.com/Parskatt/DKM)]
- Domain Generalized Stereo Matching via Hierarchical Visual Transformation. [[PUB](https://openaccess.thecvf.com/content/CVPR2023/html/Chang_Domain_Generalized_Stereo_Matching_via_Hierarchical_Visual_Transformation_CVPR_2023_paper.html)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Enhancing Deformable Local Features by Jointly Learning To Detect and Describe Keypoints. [[PUB](https://openaccess.thecvf.com/content/CVPR2023/html/Potje_Enhancing_Deformable_Local_Features_by_Jointly_Learning_To_Detect_and_CVPR_2023_paper.html)] [[CODE](https://github.com/verlab/DALF_CVPR_2023)] [**`pc.`**] [**`oth.`**]
- Fine-grained Image-text Matching by Cross-modal Hard Aligning Network. [[PUB](https://doi.org/10.1109/CVPR52729.2023.01847)] [[CODE](https://github.com/ppanzx/CHAN)] [**`dep.`**]
- FlowFormer++: Masked Cost Volume Autoencoding for Pretraining Optical Flow Estimation. [[PUB](https://doi.org/10.1109/CVPR52729.2023.00160)]
- G-MSM: Unsupervised Multi-Shape Matching With Graph-Based Affinity Priors. [[PUB](https://openaccess.thecvf.com/content/CVPR2023/html/Eisenberger_G-MSM_Unsupervised_Multi-Shape_Matching_With_Graph-Based_Affinity_Priors_CVPR_2023_paper.html)] [**`pc.`**] [**`dep.`**]
- GradICON: Approximate Diffeomorphisms via Gradient Inverse Consistency. [[PUB](https://openaccess.thecvf.com/content/CVPR2023/html/Tian_GradICON_Approximate_Diffeomorphisms_via_Gradient_Inverse_Consistency_CVPR_2023_paper.html)] [[CODE](https://github.com/uncbiag/ICON)] [**`medi.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Hidden Gems: 4D Radar Scene Flow Learning Using Cross-Modal Supervision. [[PUB](https://openaccess.thecvf.com/content/CVPR2023/html/Ding_Hidden_Gems_4D_Radar_Scene_Flow_Learning_Using_Cross-Modal_Supervision_CVPR_2023_paper.html)] [[CODE](https://github.com/Toytiny/CMFlow)] [**`dep.`**] [**`oth.`**]
- High-Frequency Stereo Matching Network. [[PUB](https://openaccess.thecvf.com/content/CVPR2023/html/Zhao_High-Frequency_Stereo_Matching_Network_CVPR_2023_paper.html)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Implicit Neural Head Synthesis via Controllable Local Deformation Fields. [[PUB](https://doi.org/10.1109/CVPR52729.2023.00048)]
- Indescribable Multi-modal Spatial Evaluator. [[PUB](https://arxiv.org/pdf/2303.00369.pdf)] [[CODE](https://github.com/Kid-Liet/IMSE)] [**`medi.`**]
- Instant Multi-View Head Capture through Learnable Registration. [[PUB](https://doi.org/10.1109/CVPR52729.2023.00081)]
- Iterative Geometry Encoding Volume for Stereo Matching. [[PUB](https://openaccess.thecvf.com/content/CVPR2023/html/Xu_Iterative_Geometry_Encoding_Volume_for_Stereo_Matching_CVPR_2023_paper.html)] [[CODE](https://github.com/gangweiX/IGEV)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Joint Appearance and Motion Learning for Efficient Rolling Shutter Correction. [[PUB](https://doi.org/10.1109/CVPR52729.2023.00549)] [[CODE](https://github.com/GitCVfb/JAMNet)] [**`dep.`**]
- Learning Semantic Relationship among Instances for Image-Text Matching. [[PUB](https://doi.org/10.1109/CVPR52729.2023.01455)] [[CODE](https://github.com/CrossmodalGroup/HREM)]
- Learning the Distribution of Errors in Stereo Matching for Joint Disparity and Uncertainty Estimation. [[PUB](https://openaccess.thecvf.com/content/CVPR2023/html/Chen_Learning_the_Distribution_of_Errors_in_Stereo_Matching_for_Joint_CVPR_2023_paper.html)] [[CODE](https://github.com/lly00412/SEDNet.git)] [**`oth.`**]
- Local-to-Global Registration for Bundle-Adjusting Neural Radiance Fields. [[PUB](https://doi.org/10.1109/CVPR52729.2023.00799)]
- Masked Representation Learning for Domain Generalized Stereo Matching. [[PUB](https://openaccess.thecvf.com/content/CVPR2023/html/Rao_Masked_Representation_Learning_for_Domain_Generalized_Stereo_Matching_CVPR_2023_paper.html)] [**`dep.`**] [**`oth.`**]
- Neural Intrinsic Embedding for Non-Rigid Point Cloud Matching. [[PUB](https://openaccess.thecvf.com/content/CVPR2023/html/Jiang_Neural_Intrinsic_Embedding_for_Non-Rigid_Point_Cloud_Matching_CVPR_2023_paper.html)] [**`pc.`**] [**`dep.`**]
- ObjectMatch: Robust Registration using Canonical Object Correspondences. [[PUB](https://doi.org/10.1109/CVPR52729.2023.01257)]
- PanoSwin: A Pano-Style Swin Transformer for Panorama Understanding. [[PUB](https://openaccess.thecvf.com/content/CVPR2023/html/Ling_PanoSwin_A_Pano-Style_Swin_Transformer_for_Panorama_Understanding_CVPR_2023_paper.html)] [**`dep.`**] [**`oth.`**]
- PATS: Patch Area Transportation With Subdivision for Local Feature Matching. [[PUB](https://openaccess.thecvf.com/content/CVPR2023/html/Ni_PATS_Patch_Area_Transportation_With_Subdivision_for_Local_Feature_Matching_CVPR_2023_paper.html)] [**`dep.`**] [**`oth.`**]
- PEAL: Prior-embedded Explicit Attention Learning for Low-overlap Point Cloud Registration. [[PUB](https://doi.org/10.1109/CVPR52729.2023.01698)] [**`pc.`**]
- PMatch: Paired Masked Image Modeling for Dense Geometric Matching. [[PUB](https://doi.org/10.1109/CVPR52729.2023.02098)] [[CODE](https://github.com/ShngJZ/PMatch)]
- Rethinking Optical Flow from Geometric Matching Consistent Perspective. [[PUB](https://doi.org/10.1109/CVPR52729.2023.00135)] [[CODE](https://github.com/DQiaole/MatchFlow)]
- Robust Multiview Point Cloud Registration with Reliable Pose Graph Initialization and History Reweighting. [[PUB](https://doi.org/10.1109/CVPR52729.2023.00917)] [[CODE](https://github.com/WHU-USI3DV/SGHR)] [**`pc.`**]
- Robust Outlier Rejection for 3D Registration with Variational Bayes. [[PUB](https://doi.org/10.1109/CVPR52729.2023.00117)] [[CODE](https://github.com/Jiang-HB/VBReg)] [**`pc.`**]
- SCOOP: Self-Supervised Correspondence and Optimization-Based Scene Flow. [[PUB](https://openaccess.thecvf.com/content/CVPR2023/html/Lang_SCOOP_Self-Supervised_Correspondence_and_Optimization-Based_Scene_Flow_CVPR_2023_paper.html)] [[CODE](https://github.com/itailang/scoop)] [**`pc.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Self-Supervised 3D Scene Flow Estimation Guided by Superpoints. [[PUB](https://openaccess.thecvf.com/content/CVPR2023/html/Shen_Self-Supervised_3D_Scene_Flow_Estimation_Guided_by_Superpoints_CVPR_2023_paper.html)] [[CODE](https://github.com/supersyq/spflownet)] [**`pc.`**] [**`dep.`**] [**`oth.`**]
- Sliced Optimal Partial Transport. [[PUB](https://openaccess.thecvf.com/content/CVPR2023/html/Bai_Sliced_Optimal_Partial_Transport_CVPR_2023_paper.html)] [[CODE](https://github.com/Baio0/sliced_opt)] [**`pc.`**]
- Spring: A High-Resolution High-Detail Dataset and Benchmark for Scene Flow, Optical Flow and Stereo. [[PUB](https://doi.org/10.1109/CVPR52729.2023.00482)]
- Stitchable Neural Networks. [[PUB](https://openaccess.thecvf.com/content/CVPR2023/html/Pan_Stitchable_Neural_Networks_CVPR_2023_paper.html)] [[CODE](https://github.com/ziplab/SN-Net)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Tangentially Elongated Gaussian Belief Propagation for Event-Based Incremental Optical Flow Estimation. [[PUB](https://doi.org/10.1109/CVPR52729.2023.02101)] [[CODE](https://github.com/DensoITLab/tegbp/)]
- Unsupervised Cumulative Domain Adaptation for Foggy Scene Optical Flow. [[PUB](https://doi.org/10.1109/CVPR52729.2023.00923)] [**`oth.`**]
- Unsupervised Deep Asymmetric Stereo Matching With Spatially-Adaptive Self-Similarity. [[PUB](https://openaccess.thecvf.com/content/CVPR2023/html/Song_Unsupervised_Deep_Asymmetric_Stereo_Matching_With_Spatially-Adaptive_Self-Similarity_CVPR_2023_paper.html)] [**`oth.`**]
- Unsupervised Deep Probabilistic Approach for Partial Point Cloud Registration. [[PUB](https://doi.org/10.1109/CVPR52729.2023.01308)] [**`pc.`**]
- Unsupervised Visible-Infrared Person Re-Identification via Progressive Graph Matching and Alternate Learning. [[PUB](https://openaccess.thecvf.com/content/CVPR2023/html/Wu_Unsupervised_Visible-Infrared_Person_Re-Identification_via_Progressive_Graph_Matching_and_Alternate_CVPR_2023_paper.html)] [[CODE](https://github.com/zesenwu23/usl-vi-reid)] [**`oth.`**]

### ICCV
- 2D3D-MATR: 2D-3D Matching Transformer for Detection-free Registration between Images and Point Clouds. [[PUB](https://doi.org/10.1109/ICCV51070.2023.01299)] [[CODE](https://github.com/minhaolee/2D3DMATR)] [**`pc.`**]
- AccFlow: Backward Accumulation for Long-Range Optical Flow. [[PUB](https://doi.org/10.1109/ICCV51070.2023.01113)] [[CODE](https://github.com/mulns/AccFlow)]
- AutoSynth: Learning to Generate 3D Training Data for Object Point Cloud Registration. [[PUB](https://doi.org/10.1109/ICCV51070.2023.00827)] [**`pc.`**]
- Batch-based Model Registration for Fast 3D Sherd Reconstruction. [[PUB](https://doi.org/10.1109/ICCV51070.2023.01335)]
- Boosting Few-shot Action Recognition with Graph-guided Hybrid Matching. [[PUB](https://openaccess.thecvf.com/content/ICCV2023/html/Xing_Boosting_Few-shot_Action_Recognition_with_Graph-guided_Hybrid_Matching_ICCV_2023_paper.html)] [[CODE](https://github.com/jiazheng-xing/GgHM)] [**`dep.`**]
- Center-Based Decoupled Point Cloud Registration for 6D Object Pose Estimation. [[PUB](https://doi.org/10.1109/ICCV51070.2023.00317)] [[CODE](https://github.com/JiangHB/CenterReg)] [**`pc.`**]
- Chasing clouds: Differentiable volumetric rasterisation of point clouds as a  highly efficient and accurate loss for large-scale deformable 3D registration. [[PUB](https://doi.org/10.1109/ICCV51070.2023.00737)] [[CODE](https://github.com/mattiaspaul/ChasingClouds)] [**`pc.`**]
- CroCo v2: Improved Cross-view Completion Pre-training for Stereo Matching and Optical Flow. [[PUB](https://doi.org/10.1109/ICCV51070.2023.01647)]
- DELFlow: Dense Efficient Learning of Scene Flow for Large-Scale Point Clouds. [[PUB](https://openaccess.thecvf.com/content/ICCV2023/html/Peng_DELFlow_Dense_Efficient_Learning_of_Scene_Flow_for_Large-Scale_Point_ICCV_2023_paper.html)] [[CODE](https://github.com/irmvlab/delflow)] [**`pc.`**] [**`data.`**] [**`oth.`**]
- Density-invariant Features for Distant Point Cloud Registration. [[PUB](https://doi.org/10.1109/ICCV51070.2023.01670)] [[CODE](https://github.com/liuQuan98/GCL)] [**`pc.`**]
- DReg-NeRF: Deep Registration for Neural Radiance Fields. [[PUB](https://doi.org/10.1109/ICCV51070.2023.02075)] [[CODE](https://github.com/AIBluefisher/DReg-NeRF)]
- ELFNet: Evidential Local-global Fusion for Stereo Matching. [[PUB](https://openaccess.thecvf.com/content/ICCV2023/html/Lou_ELFNet_Evidential_Local-global_Fusion_for_Stereo_Matching_ICCV_2023_paper.html)] [[CODE](https://github.com/jimmy19991222/ELFNet)] [**`dep.`**] [**`oth.`**]
- EMR-MSF: Self-Supervised Recurrent Monocular Scene Flow Exploiting Ego-Motion Rigidity. [[PUB](https://openaccess.thecvf.com/content/ICCV2023/html/Jiang_EMR-MSF_Self-Supervised_Recurrent_Monocular_Scene_Flow_Exploiting_Ego-Motion_Rigidity_ICCV_2023_paper.html)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- End2End Multi-View Feature Matching with Differentiable Pose Optimization. [[PUB](https://openaccess.thecvf.com/content/ICCV2023/html/Roessle_End2End_Multi-View_Feature_Matching_with_Differentiable_Pose_Optimization_ICCV_2023_paper.html)] [**`pc.`**] [**`data.`**] [**`dep.`**]
- EP2P-Loc: End-to-End 3D Point to 2D Pixel Localization for Large-Scale Visual Localization. [[PUB](https://openaccess.thecvf.com/content/ICCV2023/html/Kim_EP2P-Loc_End-to-End_3D_Point_to_2D_Pixel_Localization_for_Large-Scale_ICCV_2023_paper.html)] [[CODE](https://github.com/minnjung/ep2p-loc)] [**`pc.`**] [**`dep.`**]
- Event-based Temporally Dense Optical Flow Estimation with Sequential Learning. [[PUB](https://doi.org/10.1109/ICCV51070.2023.00901)]
- Explicit Motion Disentangling for Efficient Optical Flow Estimation. [[PUB](https://doi.org/10.1109/ICCV51070.2023.00873)] [[CODE](https://github.com/gddcx/EMD-Flow)] [**`oth.`**]
- Fast Neural Scene Flow. [[PUB](https://openaccess.thecvf.com/content/ICCV2023/html/Li_Fast_Neural_Scene_Flow_ICCV_2023_paper.html)] [[CODE](https://github.com/lilac-lee/fastnsf)] [**`pc.`**] [**`dep.`**] [**`oth.`**]
- Forward Flow for Novel View Synthesis of Dynamic Scenes. [[PUB](https://openaccess.thecvf.com/content/ICCV2023/html/Guo_Forward_Flow_for_Novel_View_Synthesis_of_Dynamic_Scenes_ICCV_2023_paper.html)] [**`pc.`**] [**`dep.`**] [**`oth.`**]
- GAFlow: Incorporating Gaussian Attention into Optical Flow. [[PUB](https://doi.org/10.1109/ICCV51070.2023.00884)] [[CODE](https://github.com/LA30/GAFlow)]
- Generalized Differentiable RANSAC. [[PUB](https://openaccess.thecvf.com/content/ICCV2023/html/Wei_Generalized_Differentiable_RANSAC_ICCV_2023_paper.html)] [[CODE](https://github.com/weitong8591/differentiable_ransac)] [**`pc.`**] [**`dep.`**] [**`oth.`**]
- GlueStick: Robust Image Matching by Sticking Points and Lines Together. [[PUB](https://doi.org/10.1109/ICCV51070.2023.00890)] [[CODE](https://github.com/cvg/GlueStick)]
- GraphAlign: Enhancing Accurate Feature Alignment by Graph matching for Multi-Modal 3D Object Detection. [[PUB](https://openaccess.thecvf.com/content/ICCV2023/html/Song_GraphAlign_Enhancing_Accurate_Feature_Alignment_by_Graph_matching_for_Multi-Modal_ICCV_2023_paper.html)] [**`pc.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Graph Matching with Bi-level Noisy Correspondence. [[PUB](https://openaccess.thecvf.com/content/ICCV2023/html/Lin_Graph_Matching_with_Bi-level_Noisy_Correspondence_ICCV_2023_paper.html)] [[CODE](https://github.com/XLearning-SCU/2023-ICCV-COMMON)] [**`data.`**] [**`oth.`**]
- Grounded Image Text Matching with Mismatched Relation Reasoning. [[PUB](https://doi.org/10.1109/ICCV51070.2023.00278)]
- Guiding Local Feature Matching with Surface Curvature. [[PUB](https://openaccess.thecvf.com/content/ICCV2023/html/Wang_Guiding_Local_Feature_Matching_with_Surface_Curvature_ICCV_2023_paper.html)] [**`pc.`**] [**`data.`**] [**`dep.`**]
- IHNet: Iterative Hierarchical Network Guided by High-Resolution Estimated Information for Scene Flow Estimation. [[PUB](https://openaccess.thecvf.com/content/ICCV2023/html/Wang_IHNet_Iterative_Hierarchical_Network_Guided_by_High-Resolution_Estimated_Information_for_ICCV_2023_paper.html)] [[CODE](https://github.com/wangyunlhr/IHNet)] [**`pc.`**] [**`oth.`**]
- Improving Transformer-based Image Matching by Cascaded Capturing Spatially Informative Keypoints. [[PUB](https://doi.org/10.1109/ICCV51070.2023.01114)]
- Learning Optical Flow from Event Camera with Rendered Dataset. [[PUB](https://doi.org/10.1109/ICCV51070.2023.00903)] [[CODE](https://github.com/boomluo02/ADMFlow)]
- Learning Symmetry-Aware Geometry Correspondences for 6D Object Pose Estimation. [[PUB](https://openaccess.thecvf.com/content/ICCV2023/html/Zhao_Learning_Symmetry-Aware_Geometry_Correspondences_for_6D_Object_Pose_Estimation_ICCV_2023_paper.html)] [[CODE](https://github.com/hikvision-research/GCPose)] [**`pc.`**]
- Leveraging Intrinsic Properties for Non-Rigid Garment Alignment. [[PUB](https://openaccess.thecvf.com/content/ICCV2023/html/Lin_Leveraging_Intrinsic_Properties_for_Non-Rigid_Garment_Alignment_ICCV_2023_paper.html)] [**`pc.`**] [**`data.`**] [**`oth.`**]
- LightGlue: Local Feature Matching at Light Speed. [[PUB](https://openaccess.thecvf.com/content/ICCV2023/html/Lindenberger_LightGlue_Local_Feature_Matching_at_Light_Speed_ICCV_2023_paper.html)] [[CODE](https://github.com/cvg/lightglue)] [**`pc.`**] [**`dep.`**]
- MPI-Flow: Learning Realistic Optical Flow with Multiplane Images. [[PUB](https://doi.org/10.1109/ICCV51070.2023.01274)] [[CODE](https://github.com/Sharpiless/MPI-Flow)]
- Multi-Scale Bidirectional Recurrent Network with Hybrid Correlation for Point Cloud Based Scene Flow Estimation. [[PUB](https://openaccess.thecvf.com/content/ICCV2023/html/Cheng_Multi-Scale_Bidirectional_Recurrent_Network_with_Hybrid_Correlation_for_Point_Cloud_ICCV_2023_paper.html)] [[CODE](https://github.com/cwc1260/MSBRN)] [**`pc.`**] [**`dep.`**] [**`oth.`**]
- Occ2Net: Robust Image Matching Based on 3D Occupancy Estimation for Occluded Regions. [[PUB](https://doi.org/10.1109/ICCV51070.2023.00885)]
- Occluded Gait Recognition via Silhouette Registration Guided by Automated Occlusion Degree Estimation. [[PUB](https://doi.org/10.1109/ICCVW60793.2023.00344)]
- Panoramas from Photons. [[PUB](https://openaccess.thecvf.com/content/ICCV2023/html/Jungerman_Panoramas_from_Photons_ICCV_2023_paper.html)] [**`rs.`**]
- Parallax-Tolerant Unsupervised Deep Image Stitching. [[PUB](https://doi.org/10.1109/ICCV51070.2023.00680)] [[CODE](https://github.com/nie-lang/UDIS2)]
- Parameterized Cost Volume for Stereo Matching. [[PUB](https://openaccess.thecvf.com/content/ICCV2023/html/Zeng_Parameterized_Cost_Volume_for_Stereo_Matching_ICCV_2023_paper.html)] [**`oth.`**]
- Point-TTA: Test-Time Adaptation for Point Cloud Registration Using Multitask Meta-Auxiliary Learning. [[PUB](https://doi.org/10.1109/ICCV51070.2023.01512)] [**`pc.`**]
- PointMBF: A Multi-scale Bidirectional Fusion Network for Unsupervised RGB-D Point Cloud Registration. [[PUB](https://doi.org/10.1109/ICCV51070.2023.01622)] [[CODE](https://github.com/phdymz/PointMBF)] [**`pc.`**]
- Preserving Tumor Volumes for Unsupervised Medical Image Registration. [[PUB](https://doi.org/10.1109/ICCV51070.2023.01939)]
- RegFormer: An Efficient Projection-Aware Transformer Network for Large-Scale Point Cloud Registration. [[PUB](https://doi.org/10.1109/ICCV51070.2023.00776)] [[CODE](https://github.com/IRMVLab/RegFormer)] [**`pc.`**]
- Rethinking Point Cloud Registration as Masking and Reconstruction. [[PUB](https://doi.org/10.1109/ICCV51070.2023.01624)] [[CODE](https://github.com/CGuangyan-BIT/MRA)] [**`pc.`**]
- RPEFlow: Multimodal Fusion of RGB-PointCloud-Event for Joint Optical Flow and Scene Flow Estimation. [[PUB](https://doi.org/10.1109/ICCV51070.2023.00920)]
- Scene-Aware Feature Matching. [[PUB](https://openaccess.thecvf.com/content/ICCV2023/html/Lu_Scene-Aware_Feature_Matching_ICCV_2023_paper.html)] [**`dep.`**] [**`oth.`**]
- Semantic Attention Flow Fields for Monocular Dynamic Scene Decomposition. [[PUB](https://openaccess.thecvf.com/content/ICCV2023/html/Liang_Semantic_Attention_Flow_Fields_for_Monocular_Dynamic_Scene_Decomposition_ICCV_2023_paper.html)] [**`oth.`**]
- SemARFlow: Injecting Semantics into Unsupervised Optical Flow Estimation for Autonomous Driving. [[PUB](https://doi.org/10.1109/ICCV51070.2023.00877)] [[CODE](https://github.com/duke-vision/semantic-unsup-flow-release)]
- SiLK: Simple Learned Keypoints. [[PUB](https://openaccess.thecvf.com/content/ICCV2023/html/Gleize_SiLK_Simple_Learned_Keypoints_ICCV_2023_paper.html)] [[CODE](https://github.com/facebookresearch/silk)] [**`pc.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- SIRA-PCR: Sim-to-Real Adaptation for 3D Point Cloud Registration. [[PUB](https://doi.org/10.1109/ICCV51070.2023.01324)] [[CODE](https://github.com/Chen-Suyi/SIRA_Pytorc.h)] [**`pc.`**]
- Synchronize Feature Extracting and Matching: A Single Branch Framework for 3D Object Tracking. [[PUB](https://openaccess.thecvf.com/content/ICCV2023/html/Ma_Synchronize_Feature_Extracting_and_Matching_A_Single_Branch_Framework_for_ICCV_2023_paper.html)] [**`pc.`**] [**`data.`**] [**`dep.`**]
- Taming Contrast Maximization for Learning Sequential, Low-latency, Event-based Optical Flow. [[PUB](https://doi.org/10.1109/ICCV51070.2023.00889)]
- TMA: Temporal Motion Aggregation for Event-based Optical Flow. [[PUB](https://doi.org/10.1109/ICCV51070.2023.00888)] [[CODE](https://github.com/ispc-lab/TMA)]
- Towards Nonlinear-Motion-Aware and Occlusion-Robust Rolling Shutter Correction. [[PUB](https://doi.org/10.1109/ICCV51070.2023.00980)] [[CODE](https://github.com/DelinQu/qrsc)]
- Towards Saner Deep Image Registration. [[PUB](https://doi.org/10.1109/ICCV51070.2023.01145)]
- Uncertainty Guided Adaptive Warping for Robust and Efficient Stereo Matching. [[PUB](https://openaccess.thecvf.com/content/ICCV2023/html/Jing_Uncertainty_Guided_Adaptive_Warping_for_Robust_and_Efficient_Stereo_Matching_ICCV_2023_paper.html)] [**`dep.`**] [**`oth.`**]
- VideoFlow: Exploiting Temporal Cues for Multi-frame Optical Flow Estimation. [[PUB](https://doi.org/10.1109/ICCV51070.2023.01146)] [[CODE](https://github.com/XiaoyuShi97/VideoFlow)]

### NeurIPS
- Continuous Parametric Optical Flow. [[PUB](http://papers.nips.cc/paper_files/paper/2023/hash/49f42aafbcce59b2665640cb9f3d794f-Abstract-Conference.html)]
- Differentiable Registration of Images and LiDAR Point Clouds with VoxelPoint-to-Pixel Matching. [[PUB](https://proceedings.neurips.cc//paper_files/paper/2023/hash/a0a53fefef4c2ad72d5ab79703ba70cb-Abstract-Conference.html)] [[CODE](https://github.com/junshengzhou/VP2P-Match)] [**`pc.`**]
- E2PNet: Event to Point Cloud Registration with Spatio-Temporal Representation Learning. [[PUB](https://proceedings.neurips.cc//paper_files/paper/2023/hash/3a2d1bf9bc0a9794cf82c1341a7a75e6-Abstract-Conference.html)] [**`pc.`**]
- FlowCam: Training Generalizable 3D Radiance Fields without Camera Poses via Pixel-Aligned Scene Flow. [[PUB](https://papers.nips.cc/paper_files/paper/2023/hash/0534abc9e6db91683d82186ef0d68202-Abstract-Conference.html)] [[CODE](https://github.com/cameronosmith/FlowCam)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- GMSF: Global Matching Scene Flow. [[PUB](https://papers.nips.cc/paper_files/paper/2023/hash/cb1c4782f159b55380b4584671c4fd88-Abstract-Conference.html)] [[CODE](https://github.com/ZhangYushan3/GMSF)] [**`pc.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Improving Graph Matching with Positional Reconstruction Encoder-Decoder Network. [[PUB](https://papers.nips.cc/paper_files/paper/2023/hash/6cd3ac24cdb789beeaa9f7145670fcae-Abstract-Conference.html)] [**`pc.`**] [**`dep.`**] [**`oth.`**]
- Lung250M-4B: A Combined 3D Dataset for CT- and Point Cloud-Based Intra-Patient Lung Registration. [[PUB](http://papers.nips.cc/paper_files/paper/2023/hash/abf37695a4562ac4c05194d717d47eec-Abstract-Datasets_and_Benchmarks.html)] [**`data.`**] [**`pc.`**]
- LVM-Med: Learning Large-Scale Self-Supervised Vision Models for Medical Imaging via Second-order Graph Matching. [[PUB](https://papers.nips.cc/paper_files/paper/2023/hash/58cc11cda2a2679e8af5c6317aed0af8-Abstract-Conference.html)] [[CODE](https://github.com/duyhominhnguyen/LVM-Med)] [**`medi.`**] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Non-Rigid Shape Registration via Deep Functional Maps Prior. [[PUB](https://proceedings.neurips.cc//paper_files/paper/2023/hash/b654d6150630a5ba5df7a55621390daf-Abstract-Conference.html)] [[CODE](https://github.com/rqhuang88/DFR)]
- PanoGRF: Generalizable Spherical Radiance Fields for Wide-baseline Panoramas. [[PUB](https://papers.nips.cc/paper_files/paper/2023/hash/16049e0c3f47899091ac46f8b3afb178-Abstract-Conference.html)] [[CODE](https://github.com/thucz/PanoGRF)] [**`nat.`**] [**`data.`**] [**`oth.`**]
- SE(3) Diffusion Model-based Point Cloud Registration for Robust 6D Object Pose Estimation. [[PUB](https://proceedings.neurips.cc//paper_files/paper/2023/hash/43069caa6776eac8bca4bfd74d4a476d-Abstract-Conference.html)] [**`pc.`**]
- Self-Supervised Motion Magnification by Backpropagating Through Optical Flow. [[PUB](http://papers.nips.cc/paper_files/paper/2023/hash/00ed9ab006311be67879ecef8f80d7c5-Abstract-Conference.html)]
- The Surprising Effectiveness of Diffusion Models for Optical Flow and Monocular Depth Estimation. [[PUB](http://papers.nips.cc/paper_files/paper/2023/hash/7c119415672ae2186e17d492e1d5da2f-Abstract-Conference.html)]
- Unsupervised Optical Flow Estimation with Dynamic Timing Representation for Spike Camera. [[PUB](http://papers.nips.cc/paper_files/paper/2023/hash/96810b6d4752abe7bfb91f234c51e9e6-Abstract-Conference.html)]

### ICML
- Efficient Algorithms for Exact Graph Matching on Correlated Stochastic Block Models with Constant Correlation. [[PUB](https://proceedings.mlr.press/v202/yang23l.html)] [[CODE](https://github.com/cabaksa/csbm_matching)] [**`oth.`**]
- Rethinking Explaining Graph Neural Networks via Non-parametric Subgraph Matching. [[PUB](https://proceedings.mlr.press/v202/wu23j.html)] [[CODE](https://github.com/smiles724/MatchExplainer)] [**`dep.`**] [**`oth.`**]
- SeedGNN: Graph Neural Network for Supervised Seeded Graph Matching. [[PUB](https://proceedings.mlr.press/v202/yu23h.html)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Topologically Faithful Image Segmentation via Induced Matching of Persistence Barcodes. [[PUB](https://proceedings.mlr.press/v202/stucki23a.html)]
- Wasserstein Barycenter Matching for Graph Size Generalization of Message Passing Neural Networks. [[PUB](https://proceedings.mlr.press/v202/chu23a.html)] [**`dep.`**]

### ICLR
- DFlow: Learning to Synthesize Better Optical Flow Datasets via a Differentiable Pipeline. [[PUB](https://openreview.net/forum?id=5O2uzDusEN5)] [**`oth.`**]
- Matching receptor to odorant with protein language and graph neural networks. [[PUB](https://openreview.net/pdf?id=q9VherQJd8_)] [**`medi.`**] [**`data.`**] [**`dep.`**]
- Mosaic Representation Learning for Self-supervised Visual Pre-training. [[PUB](https://openreview.net/pdf?id=JAezPMehaUu)] [[CODE](https://github.com/DerrickWang005/MosRep.git)] [**`dep.`**] [**`oth.`**]
- Revocable Deep Reinforcement Learning with Affinity Regularization for Outlier-Robust Graph Matching. [[PUB](https://openreview.net/pdf?id=QjQibO3scV_)] [[CODE](https://github.com/Thinklab-SJTU/RGM.git)] [**`dep.`**] [**`oth.`**]

### AAAI
- Bidirectional Optical Flow NeRF: High Accuracy and High Quality under Fewer Views. [[PUB](https://doi.org/10.1609/aaai.v37i1.25109)]
- Exploit Domain-Robust Optical Flow in Domain Adaptive Video Semantic Segmentation. [[PUB](https://doi.org/10.1609/aaai.v37i1.25140)] [[CODE](https://github.com/EdenHazardan/SFC)] [**`oth.`**]
- Fourier-Net: Fast Image Registration with Band-Limited Deformation. [[PUB](https://doi.org/10.1609/aaai.v37i1.25182)] [[CODE](https://github.com/xi-jia/Fourier-Net)]
- Learned Distributed Image Compression with Multi-Scale Patch Matching in Feature Domain. [[PUB](https://doi.org/10.1609/aaai.v37i4.25551)] [**`dep.`**]
- MIDMs: Matching Interleaved Diffusion Models for Exemplar-Based Image Translation. [[PUB](https://doi.org/10.1609/aaai.v37i2.25313)] [**`dep.`**]
- ParaFormer: Parallel Attention Transformer for Efficient Feature Matching. [[PUB](https://doi.org/10.1609/aaai.v37i2.25275)] [**`dep.`**] [**`oth.`**]
- Pixel-Wise Warping for Deep Image Stitching. [[PUB](https://doi.org/10.1609/aaai.v37i1.25202)]
- Rethinking Rotation Invariance with Point Cloud Registration. [[PUB](https://doi.org/10.1609/aaai.v37i3.25438)] [[CODE](https://github.com/Crane-YU/rethink_rotation)] [**`pc.`**]
- Self-Supervised Bidirectional Learning for Graph Matching. [[PUB](https://doi.org/10.1609/aaai.v37i6.25943)] [**`dep.`**] [**`oth.`**]
- Self-Supervised Joint Dynamic Scene Reconstruction and Optical Flow Estimation for Spiking Camera. [[PUB](https://doi.org/10.1609/aaai.v37i1.25108)]
- Stroke Extraction of Chinese Character Based on Deep Structure Deformable Image Registration. [[PUB](https://doi.org/10.1609/aaai.v37i1.25220)] [[CODE](https://github.com/MengLi-l1/StrokeExtraction)] [**`dep.`**]
- TopicFM: Robust and Interpretable Topic-Assisted Feature Matching. [[PUB](https://doi.org/10.1609/aaai.v37i2.25341)] [[CODE](https://github.com/truongkhang/topicfm)] [**`dep.`**]
- Universe Points Representation Learning for Partial Multi-Graph Matching. [[PUB](https://doi.org/10.1609/aaai.v37i2.25290)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Unsupervised Hierarchical Domain Adaptation for Adverse Weather Optical Flow. [[PUB](https://doi.org/10.1609/aaai.v37i3.25490)] [**`oth.`**]

### IJCAI
- APR: Online Distant Point Cloud Registration through Aggregated Point Cloud Reconstruction. [[PUB](https://doi.org/10.24963/ijcai.2023/134)] [[CODE](https://github.com/liuQuan98/APR)]
- Image Composition with Depth Registration. [[PUB](https://doi.org/10.24963/ijcai.2023/126)]
- IMF: Integrating Matched Features Using Attentive Logit in Knowledge Distillation. [[PUB](https://doi.org/10.24963/ijcai.2023/108)]
- Spatially Constrained Adversarial Attack Detection and Localization in the Representation Space of Optical Flow Networks. [[PUB](https://doi.org/10.24963/ijcai.2023/107)]
- SSML-QNet: Scale-Separative Metric Learning Quadruplet Network for Multi-modal Image Patch Matching. [[PUB](https://doi.org/10.24963/ijcai.2023/511)]

### TPAMI
- 3D Point-Voxel Correlation Fields for Scene Flow Estimation. [[PUB](https://doi.org/10.1109/TPAMI.2023.3294355)] [**`pc.`**] [**`oth.`**]
- A Deep Framework for Hyperspectral Image Fusion Between Different Satellites. [[PUB](https://doi.org/10.1109/TPAMI.2022.3229433)] [**`rs.`**] [**`dep.`**]
- ASH: A Modern Framework for Parallel Spatial Hashing in 3D Perception. [[PUB](https://doi.org/10.1109/TPAMI.2022.3214347)] [**`pc.`**]
- Certifiably Optimal Outlier-Robust Geometric Perception: Semidefinite Relaxations and Scalable Global Optimization. [[PUB](https://doi.org/10.1109/TPAMI.2022.3179463)] [[CODE](https://github.com/MIT-SPARK/CertifiablyRobustPerception)] [**`pc.`**]
- Combinatorial Learning of Robust Deep Graph Matching: An Embedding Based Approach. [[PUB](https://doi.org/10.1109/TPAMI.2020.3005590)] [**`dep.`**] [**`oth.`**]
- Digging Into Uncertainty-Based Pseudo-Label for Robust Stereo Matching. [[PUB](https://doi.org/10.1109/TPAMI.2023.3300976)] [[CODE](https://github.com/gallenszl/ucfnet)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Duality-Induced Regularizer for Semantic Matching Knowledge Graph Embeddings. [[PUB](https://doi.org/10.1109/TPAMI.2022.3161804)] [**`data.`**]
- Learning Probabilistic Coordinate Fields for Robust Correspondences. [[PUB](https://doi.org/10.1109/TPAMI.2023.3284487)] [**`dep.`**] [**`oth.`**]
- $\mathcal {X}$-Metric: An N-Dimensional Information-Theoretic Framework for Groupwise Registration and Deep Combined Computing. [[PUB](https://ieeexplore.ieee.org/document/9965747)]
- A New Outlier Removal Strategy Based on Reliability of Correspondence Graph for Fast Point Cloud Registration. [[PUB](https://doi.org/10.1109/TPAMI.2022.3226498)] [[CODE](https://github.com/WPC-WHU/GROR)] [**`pc.`**]
- Accurate 3-DoF Camera Geo-Localization via Ground-to-Satellite Image Matching. [[PUB](https://doi.org/10.1109/TPAMI.2022.3189702)]
- An Approach to Robust ICP Initialization. [[PUB](https://doi.org/10.1109/TPAMI.2023.3287468)] [**`pc.`**]
- Cycle Registration in Persistent Homology With Applications in Topological Bootstrap. [[PUB](https://doi.org/10.1109/TPAMI.2022.3217443)] [**`pc.`**]
- DPCN++: Differentiable Phase Correlation Network for Versatile Pose Registration. [[PUB](https://doi.org/10.1109/TPAMI.2023.3317501)]
- Dynamic Keypoint Detection Network for Image Matching. [[PUB](https://doi.org/10.1109/TPAMI.2023.3307889)]
- Efficient Image and Sentence Matching. [[PUB](https://doi.org/10.1109/TPAMI.2022.3178485)]
- Fast and Robust Non-Rigid Registration Using Accelerated Majorization-Minimization. [[PUB](https://doi.org/10.1109/TPAMI.2023.3247603)] [[CODE](https://github.com/yaoyx689/AMM_NRR)] [**`pc.`**]
- Formulating Event-Based Image Reconstruction as a Linear Inverse Problem With Deep Regularization Using Optical Flow. [[PUB](https://doi.org/10.1109/TPAMI.2022.3230727)] [[CODE](https://github.com/tub-rip/event_based_image_rec_inverse_problem)]
- GeoTransformer: Fast and Robust Point Cloud Registration With Geometric Transformer. [[PUB](https://doi.org/10.1109/TPAMI.2023.3259038)] [**`pc.`**]
- HRegNet: A Hierarchical Network for Efficient and Accurate Outdoor LiDAR Point Cloud Registration. [[PUB](https://doi.org/10.1109/TPAMI.2023.3284896)] [[CODE](https://github.com/ispc-lab/HRegNet2)] [**`pc.`**]
- Hunter: Exploring High-Order Consistency for Point Cloud Registration With Severe Outliers. [[PUB](https://doi.org/10.1109/TPAMI.2023.3312592)] [**`pc.`**]
- Learning General and Distinctive 3D Local Deep Descriptors for Point Cloud Registration. [[PUB](https://doi.org/10.1109/TPAMI.2022.3175371)] [**`pc.`**]
- Multiway Non-Rigid Point Cloud Registration via Learned Functional Map Synchronization. [[PUB](https://ieeexplore.ieee.org/document/9749887)] [**`pc.`**]
- MURF: Mutually Reinforcing Multi-Modal Image Registration and Fusion. [[PUB](https://doi.org/10.1109/TPAMI.2023.3283682)]
- Optimization-Based Post-Training Quantization With Bit-Split and Stitching. [[PUB](https://doi.org/10.1109/TPAMI.2022.3159369)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- QGORE: Quadratic-Time Guaranteed Outlier Removal for Point Cloud Registration. [[PUB](https://doi.org/10.1109/TPAMI.2023.3262780)] [**`pc.`**]
- Reference-Based Image and Video Super-Resolution via $C{2}$-Matching. [[PUB](https://doi.org/10.1109/TPAMI.2022.3231089)] [[CODE](https://github.com/yumingj/C2-Matching)] [**`data.`**]
- Reformulating Optical Flow to Solve Image-Based Inverse Problems and Quantify Uncertainty. [[PUB](https://doi.org/10.1109/TPAMI.2022.3202855)]
- ResNet-LDDMM: Advancing the LDDMM Framework Using Deep Residual Networks. [[PUB](https://doi.org/10.1109/TPAMI.2022.3174908)] [**`medi.`**] [**`dep.`**] [**`oth.`**]
- Robust Point Cloud Registration Framework Based on Deep Graph Matching. [[PUB](https://arxiv.org/abs/2103.04256)] [[CODE](https://github.com/fukexue/RGM)] [**`pc.`**]
- RoReg: Pairwise Point Cloud Registration with Oriented Descriptors and Local Rotations. [[PUB](https://doi.org/10.1109/TPAMI.2023.3244951)] [[CODE](https://github.com/HpWang-whu/RoReg)] [**`pc.`**]
- SC${2}$2-PCR++: Rethinking the Generation and Selection for Efficient and Robust Point Cloud Registration. [[PUB](https://doi.org/10.1109/TPAMI.2023.3272557)] [[CODE](https://github.com/ZhiChen902/SC2-PCR-plusplus)] [**`pc.`**]
- Semi-Dense Feature Matching With Transformers and its Applications in Multiple-View Geometry. [[PUB](https://doi.org/10.1109/TPAMI.2022.3223530)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- SIGMA++: Improved Semantic-Complete Graph Matching for Domain Adaptive Object Detection. [[PUB](https://doi.org/10.1109/TPAMI.2023.3235367)] [**`oth.`**]
- Sparse-to-Dense Matching Network for Large-Scale LiDAR Point Cloud Registration. [[PUB](https://doi.org/10.1109/TPAMI.2023.3265531)] [**`pc.`**]
- STORM: Structure-Based Overlap Matching for Partial Point Cloud Registration. [[PUB](https://doi.org/10.1109/TPAMI.2022.3148308)] [**`pc.`**]
- Unsupervised Learning of Graph Matching With Mixture of Modes via Discrepancy Minimization. [[PUB](https://doi.org/10.1109/TPAMI.2023.3257830)] [**`nat.`**] [**`dep.`**] [**`oth.`**]
- You Only Train Once: Learning General and Distinctive 3D Local Descriptors. [[PUB](https://doi.org/10.1109/TPAMI.2022.3180341)] [**`pc.`**] [**`dep.`**]

### IJCV
- Fast and Accurate 3D Registration from Line Intersection Constraints. [[PUB](https://doi.org/10.1007/s11263-023-01774-1)] [**`pc.`**]
- RAFT-MSF: Self-Supervised Monocular Scene Flow Using Recurrent Optimizer. [[PUB](https://doi.org/10.1007/s11263-023-01828-4)] [**`pc.`**] [**`dep.`**] [**`oth.`**]
- Towards Fine-Grained Optimal 3D Face Dense Registration: An Iterative Dividing and Diffusing Method. [[PUB](https://doi.org/10.1007/s11263-023-01825-7)] [[CODE](https://github.com/NaughtyZZ/3D_face_dense_registration)] [**`medi.`**]

### TMI
- A Deep Learning Method for Motion Artifact Correction in Intravascular Photoacoustic Image Sequence. [[PUB](https://doi.org/10.1109/TMI.2022.3202910)]
- AFFIRM: Affinity Fusion-Based Framework for Iteratively Random Motion Correction of Multi-Slice Fetal Brain MRI. [[PUB](https://doi.org/10.1109/TMI.2022.3208277)]
- Deep Learning-Based Image Registration in Dynamic Myocardial Perfusion CT Imaging. [[PUB](https://doi.org/10.1109/TMI.2022.3214380)]
- Fetal MRI by Robust Deep Generative Prior Reconstruction and Diffeomorphic Registration. [[PUB](https://doi.org/10.1109/TMI.2022.3217725)] [**`medi.`**]
- Learn2Reg: Comprehensive Multi-Task Medical Image Registration Challenge, Dataset and Evaluation in the Era of Deep Learning. [[PUB](https://doi.org/10.1109/TMI.2022.3213983)]
- MCP-Net: Introducing Patlak Loss Optimization to Whole-Body Dynamic PET Inter-Frame Motion Correction. [[PUB](https://doi.org/10.1109/TMI.2023.3290003)]
- Meta-Learning Initializations for Interactive Medical Image Registration. [[PUB](https://doi.org/10.1109/TMI.2022.3218147)]
- Optical Co-Registration Method of Triaxial OPM-MEG and MRI. [[PUB](https://doi.org/10.1109/TMI.2023.3263167)]
- Self-Distilled Hierarchical Network for Unsupervised Deformable Image Registration. [[PUB](https://doi.org/10.1109/TMI.2023.3244333)] [[CODE](https://github.com/Blcony/SDHNet)]
- Self-Supervised Learning for Non-Rigid Registration Between Near-Isometric 3D Surfaces in Medical Imaging. [[PUB](https://doi.org/10.1109/TMI.2022.3218662)]
- X-Ray to DRR Images Translation for Efficient Multiple Objects Similarity Measures in Deformable Model 3D/2D Registration. [[PUB](https://doi.org/10.1109/TMI.2022.3218568)]

### MIA
- A robust and interpretable deep learning framework for multi-modal registration via keypoints. [[PUB](https://doi.org/10.1016/j.media.2023.102962)] [[CODE](https://github.com/alanqrwang/keymorph)]
- AMNet: Adaptive multi-level network for deformable registration of 3D brain MR images. [[PUB](https://doi.org/10.1016/j.media.2023.102740)]
- Anatomically constrained and attention-guided deep feature fusion for joint segmentation and deformable medical image registration. [[PUB](https://doi.org/10.1016/j.media.2023.102811)]
- Colonoscopy 3D video dataset with paired depth from 2D-3D registration. [[PUB](https://doi.org/10.1016/j.media.2023.102956)]
- Contrastive domain adaptation with consistency match for automated pneumonia diagnosis. [[PUB](https://doi.org/10.1016/j.media.2022.102664)]
- DragNet: Learning-based deformable registration for realistic cardiac MR sequence generation from a single frame. [[PUB](https://doi.org/10.1016/j.media.2022.102678)]
- DuSFE: Dual-Channel Squeeze-Fusion-Excitation co-attention for cross-modality registration of cardiac SPECT and CT. [[PUB](https://doi.org/10.1016/j.media.2023.102840)] [[CODE](https://github.com/XiongchaoChen/DuSFE_CrossRegistration)]
- PC-Reg: A pyramidal prediction-correction approach for large deformation image registration. [[PUB](https://doi.org/10.1016/j.media.2023.102978)]
- Prototypical few-shot segmentation for cross-institution male pelvic structures with spatial registration. [[PUB](https://doi.org/10.1016/j.media.2023.102935)] [**`medi.`**]
- QACL: Quartet attention aware closed-loop learning for abdominal MR-to-CT synthesis via simultaneous registration. [[PUB](https://doi.org/10.1016/j.media.2022.102692)]
- R2Net: Efficient and flexible diffeomorphic image registration using Lipschitz continuous residual networks. [[PUB](https://doi.org/10.1016/j.media.2023.102917)] [[CODE](https://github.com/ankitajoshi15/R2Net)]
- Robust endoscopic image mosaicking via fusion of multimodal estimation. [[PUB](https://doi.org/10.1016/j.media.2022.102709)]
- Semantic similarity metrics for image registration. [[PUB](https://doi.org/10.1016/j.media.2023.102830)]
- SpineRegNet: Spine Registration Network for volumetric MR and CT image by the joint estimation of an affine-elastic deformation field. [[PUB](https://doi.org/10.1016/j.media.2023.102786)]
- Strain estimation in aortic roots from 4D echocardiographic images using medial modeling and deformable registration. [[PUB](https://doi.org/10.1016/j.media.2023.102804)] [**`medi.`**]
- WarpPINN: Cine-MR image registration with physics-informed neural networks. [[PUB](https://doi.org/10.1016/j.media.2023.102925)] [[CODE](https://github.com/fsahli/WarpPINN)]

### MICCAI
- A Denoised Mean Teacher for Domain Adaptive Point Cloud Registration. [[PUB](https://doi.org/10.1007/978-3-031-43999-5_63)] [CODE](https://github.com/uncbiag/robot) [**`pc.`**]
- A General Stitching Solution for Whole-Brain 3D Nuclei Instance Segmentation from Microscopy Images. [[PUB](https://doi.org/10.1007/978-3-031-43901-8_5)]
- A Novel Video-CTU Registration Method with Structural Point Similarity for FURS Navigation. [[PUB](https://doi.org/10.1007/978-3-031-43996-4_12)] [**`medi.`**]
- A Patient-Specific Self-supervised Model for Automatic X-Ray/CT Registration. [[PUB](https://doi.org/10.1007/978-3-031-43996-4_49)] [CODE](https://github.com/BaochangZhang/PSSS_registration)
- An Unsupervised Multispectral Image Registration Network for Skin Diseases. [[PUB](https://doi.org/10.1007/978-3-031-43999-5_68)] [CODE](https://github.com/SH-Diao123/MSIR)
- AngioMoCo: Learning-Based Motion Correction in Cerebral Digital Subtraction Angiography. [[PUB](https://doi.org/10.1007/978-3-031-43990-2_72)] [[CODE](https://github.com/RuishengSu/AngioMoCo)]
- Co-learning Semantic-Aware Unsupervised Segmentation for Pathological Image Registration. [[PUB](https://doi.org/10.1007/978-3-031-43999-5_51)] [CODE](https://github.com/brain-intelligence-lab/GIRNet)
- CortexMorph: Fast Cortical Thickness Estimation via Diffeomorphic Registration Using VoxelMorph. [[PUB](https://doi.org/10.1007/978-3-031-43999-5_69)] [CODE](https://github.com/SCAN-NRAD/CortexMorph)
- Deep Homography Prediction for Endoscopic Camera Motion Imitation Learning. [[PUB](https://doi.org/10.1007/978-3-031-43996-4_21)] [[CODE](https://github.com/rvimlab/homography_imitation_learning)] [**`medi.`**] [**`data.`**] [**`oth.`**]
- DISA: DIfferentiable Similarity Approximation for Universal Multimodal Registration. [[PUB](https://doi.org/10.1007/978-3-031-43999-5_72)] [CODE](https://github.com/ImFusionGmbH/DISA-universal-multimodal-registration)
- Dual Domain Motion Artifacts Correction for MR Imaging Under Guidance of K-space Uncertainty. [[PUB](https://doi.org/10.1007/978-3-031-43999-5_28)] [**`medi.`**]
- Estimation of 3T MR Images from 1.5T Images Regularized with Physics Based Constraint. [[PUB](https://doi.org/10.1007/978-3-031-43999-5_13)] [**`medi.`**]
- Fast Reconstruction for Deep Learning PET Head Motion Correction. [[PUB](https://doi.org/10.1007/978-3-031-43999-5_67)] [[CODE](https://github.com/OnofreyLab/dl-hmc_fast_recon_miccai2023)]
- FocalErrorNet: Uncertainty-Aware Focal Modulation Network for Inter-modal Registration Error Estimation in Ultrasound-Guided Neurosurgery. [[PUB](https://doi.org/10.1007/978-3-031-43996-4_66)]
- FSDiffReg: Feature-Wise and Score-Wise Diffusion-Guided Unsupervised Deformable Image Registration for Cardiac Images. [[PUB](https://doi.org/10.1007/978-3-031-43999-5_62)] [CODE](https://github.com/xmed-lab/FSDiffReg.git)
- GSMorph: Gradient Surgery for Cine-MRI Cardiac Deformable Registration. [[PUB](https://doi.org/10.1007/978-3-031-43999-5_58)] [CODE](https://github.com/wulalago/GSMorph)
- Implicit Neural Representations for Joint Decomposition and Registration of Gene Expression Images in the Marmoset Brain. [[PUB](https://doi.org/10.1007/978-3-031-43999-5_61)] [CODE](https://gene-atlas.brainminds.jp/) [**`medi.`**]
- Importance Weighted Variational Cardiac MRI Registration Using Transformer and Implicit Prior. [[PUB](https://doi.org/10.1007/978-3-031-43999-5_55)]
- Inverse Consistency by Construction for Multistep Deep Registration. [[PUB](https://doi.org/10.1007/978-3-031-43999-5_65)] [CODE](https://github.com/uncbiag/ByConstructionICON) [**`medi.`**]
- Learning Expected Appearances for Intraoperative Registration During Neurosurgery. [[PUB](https://doi.org/10.1007/978-3-031-43996-4_22)] [CODE](https://github.com/rouge1616/ExApp/) [**`medi.`**]
- MoCoSR: Respiratory Motion Correction and Super-Resolution for 3D Abdominal MRI. [[PUB](https://doi.org/10.1007/978-3-031-43999-5_12)] [**`medi.`**]
- ModeT: Learning Deformable Image Registration via Motion Decomposition Transformer. [[PUB](https://doi.org/10.1007/978-3-031-43999-5_70)] [CODE](https://github.com/ZAX130/SmileCode)
- Multimodal CT and MR Segmentation of Head and Neck Organs-at-Risk. [[PUB](https://doi.org/10.1007/978-3-031-43901-8_71)] [**`medi.`**] [**`data.`**] [**`dep.`**]
- Non-iterative Coarse-to-Fine Transformer Networks for Joint Affine and Deformable Image Registration. [[PUB](https://doi.org/10.1007/978-3-031-43999-5_71)]
- Nonuniformly Spaced Control Points Based on Variational Cardiac Image Registration. [[PUB](https://doi.org/10.1007/978-3-031-43999-5_60)] [**`medi.`**]
- PCMC-T1: Free-Breathing Myocardial T1 Mapping with Physically-Constrained Motion Correction. [[PUB](https://doi.org/10.1007/978-3-031-43990-2_22)] [[CODE](https://github.com/eyalhana/PCMC-T1)]
- PIViT: Large Deformation Image Registration with Pyramid-Iterative Vision Transformer. [[PUB](https://doi.org/10.1007/978-3-031-43999-5_57)] [CODE](https://github.com/Torbjorn1997/PIViT)
- Progressively Coupling Network for Brain MRI Registration in Few-Shot Situation. [[PUB](https://doi.org/10.1007/978-3-031-43999-5_59)] [**`medi.`**]
- Regularized Kelvinlet Functions to Model Linear Elasticity for Image-to-Physical Registration of the Breast. [[PUB](https://doi.org/10.1007/978-3-031-43996-4_33)] [**`medi.`**]
- SAMConvex: Fast Discrete Optimization for CT Registration Using Self-supervised Anatomical Embedding and Correlation Pyramid. [[PUB](https://doi.org/10.1007/978-3-031-43999-5_53)]
- SPR-Net: Structural Points Based Registration for Coronary Arteries Across Systolic and Diastolic Phases. [[PUB](https://doi.org/10.1007/978-3-031-43990-2_74)] [**`medi.`**]
- StructuRegNet: Structure-Guided Multimodal 2D-3D Registration. [[PUB](https://doi.org/10.1007/978-3-031-43999-5_73)]
- Temporal Uncertainty Localization to Enable Human-in-the-Loop Analysis of Dynamic Contrast-Enhanced Cardiac MRI Datasets. [[PUB](https://doi.org/10.1007/978-3-031-43898-1_44)] [**`medi.`**] [**`data.`**] [**`dep.`**]
- Towards Multi-modal Anatomical Landmark Detection for Ultrasound-Guided Brain Tumor Resection with Contrastive Learning. [[PUB](https://doi.org/10.1007/978-3-031-43996-4_64)] [**`medi.`**] [**`dep.`**]
- TractCloud: Registration-Free Tractography Parcellation with a Novel Local-Global Streamline Point Cloud Representation. [[PUB](https://doi.org/10.1007/978-3-031-43993-3_40)]
- Unsupervised 3D Registration Through Optimization-Guided Cyclical Self-training. [[PUB](https://doi.org/10.1007/978-3-031-43999-5_64)] [CODE](https://github.com/multimodallearning/reg-cyclical-self-train)
- WarpEM: Dynamic Time Warping for Accurate Catheter Registration in EM-Guided Procedures. [[PUB](https://doi.org/10.1007/978-3-031-43990-2_75)] [**`medi.`**]
- X-Ray to CT Rigid Registration Using Scene Coordinate Regression. [[PUB](https://doi.org/10.1007/978-3-031-43999-5_74)] [CODE](https://github.com/Pragyanstha/SCR-Registration)

### IPMI
- BInGo: Bayesian Intrinsic Groupwise Registration via Explicit Hierarchical Disentanglement. [[PUB](https://doi.org/10.1007/978-3-031-34048-2_25)]
- Fast-MC-PET: A Novel Deep Learning-Aided Motion Correction and Reconstruction Framework for Accelerated PET. [[PUB](https://doi.org/10.1007/978-3-031-34048-2_40)]
- Geometric Deep Learning for Unsupervised Registration of Diffusion Magnetic Resonance Images. [[PUB](https://doi.org/10.1007/978-3-031-34048-2_43)]
- Non-rigid Medical Image Registration using Physics-informed Neural Networks. [[PUB](https://doi.org/10.1007/978-3-031-34048-2_46)]
- POLAFFINI: Efficient Feature-Based Polyaffine Initialization for Improved Non-linear Image Registration. [[PUB](https://doi.org/10.1007/978-3-031-34048-2_47)]

### JBHI
- Geometry-Consistent Adversarial Registration Model for Unsupervised Multi-Modal Medical Image Registration. [[PUB](https://doi.org/10.1109/JBHI.2023.3270199)]

### MM
- 360-Degree Panorama Generation from Few Unregistered NFoV Images. [[PUB](https://doi.org/10.1145/3581783.3612508)]
- A Capture to Registration Framework for Realistic Image Super-Resolution in the Industry Environment. [[PUB](https://doi.org/10.1145/3581783.3611973)] [**`data.`**]
- Deep Algorithm Unrolling with Registration Embedding for Pansharpening. [[PUB](https://doi.org/10.1145/3581783.3613754)]
- Efficient Micro-Expression Spotting Based on Main Directional Mean Optical Flow Feature. [[PUB](https://doi.org/10.1145/3581783.3612861)]
- Fine-Grained Music Plagiarism Detection: Revealing Plagiarists through Bipartite Graph Matching and a Comprehensive Large-Scale Dataset. [[PUB](https://doi.org/10.1145/3581783.3611831)] [[CODE](https://github.com/xuan301/BMMDet_MPDSet)] [**`data.`**] [**`oth.`**]
- FOLT: Fast Multiple Object Tracking from UAV-captured Videos Based on Optical Flow. [[PUB](https://doi.org/10.1145/3581783.3611868)]
- Giving Text More Imagination Space for Image-text Matching. [[PUB](https://doi.org/10.1145/3581783.3612103)] [**`dep.`**]
- Integrating VideoMAE based model and Optical Flow for Micro- and Macro-expression Spotting. [[PUB](https://doi.org/10.1145/3581783.3612868)]
- Learning Pixel-wise Alignment for Unsupervised Image Stitching. [[PUB](https://doi.org/10.1145/3581783.3612298)]
- Micro-Expression Spotting with Face Alignment and Optical Flow. [[PUB](https://doi.org/10.1145/3581783.3612853)]
- Multi-Spectral Image Stitching via Spatial Graph Reasoning. [[PUB](https://doi.org/10.1145/3581783.3612005)]
- MVFlow: Deep Optical Flow Estimation of Compressed Videos with Motion Vector Prior. [[PUB](https://doi.org/10.1145/3581783.3611750)]
- QA-CLIMS: Question-Answer Cross Language Image Matching for Weakly Supervised Semantic Segmentation. [[PUB](https://doi.org/10.1145/3581783.3612148)]
- S-OmniMVS: Incorporating Sphere Geometry into Omnidirectional Stereo Matching. [[PUB](https://doi.org/10.1145/3581783.3612381)] [**`oth.`**]
- Towards Deconfounded Image-Text Matching with Causal Inference. [[PUB](https://doi.org/10.1145/3581783.3612472)] [**`data.`**]
- Unlocking the Power of Cross-Dimensional Semantic Dependency for Image-Text Matching. [[PUB](https://doi.org/10.1145/3581783.3611703)] [**`data.`**]
- VQBA: Visual-Quality-Driven Bit Allocation for Low-Latency Point Cloud Streaming. [[PUB](https://doi.org/10.1145/3581783.3612486)] [**`pc.`**]
- Your Negative May not Be True Negative: Boosting Image-Text Matching with False Negative Elimination. [[PUB](https://doi.org/10.1145/3581783.3612101)] [[CODE](https://github.com/LuminosityX/FNE)] [**`dep.`**]

### CCS
- Efficient Registration-Based Encryption. [[PUB](https://doi.org/10.1145/3576915.3616596)]

### ICSE
- Challenges of Testing an Evolving Cancer Registration Support System in Practice. [[PUB](https://doi.org/10.1109/ICSE-Companion58688.2023.00102)] [**`dep.`**]

### KDD
- One-shot Joint Extraction, Registration and Segmentation of Neuroimaging Data. [[PUB](https://doi.org/10.1145/3580305.3599452)]

### TCAD
- A Highly Compressed Accelerator With Temporal Optical Flow Feature Fusion and Tensorized LSTM for Video Action Recognition on Terminal Device. [[PUB](https://doi.org/10.1109/TCAD.2023.3241113)] [**`data.`**] [**`dep.`**] [**`oth.`**]
- Mosaic-3C1S: A Low Overhead Crosstalk Suppression Scheme for Rectangular TSV Array. [[PUB](https://doi.org/10.1109/TCAD.2021.3103823)] [**`oth.`**]

### TPDS
- Faber: A Hardware/SoftWare Toolchain for Image Registration. [[PUB](https://doi.org/10.1109/TPDS.2022.3218898)]

### WWW
- Dual-grained Text-Image Olfactory Matching Model with Mutual Promotion Stages. [[PUB](https://doi.org/10.1145/3543873.3587649)]

### AISTATS
- Learning Constrained Structured Spaces with Application to Multi-Graph Matching. [[PUB](https://proceedings.mlr.press/v206/indelman23a.html)] [[CODE](https://github.com/HeddaCohenIndelman/Learning-Constrained-Structured-Spaces-with-Application-to-Multi-Graph-Matching)] [**`oth.`**]

### ICDE
- A Stitch in Time Saves Nine: Enabling Early Anomaly Detection with Correlation Analysis. [[PUB](https://doi.org/10.1109/ICDE55515.2023.00143)] [[CODE](https://github.com/YihaoAng/CAD)] [**`dep.`**] [**`oth.`**]

### SIGIR
- Multi-order Matched Neighborhood Consistent Graph Alignment in a Union Vector Space. [[PUB](https://doi.org/10.1145/3539618.3591735)] [**`dep.`**]

### STOC
- Random Graph Matching at Otter's Threshold via Counting Chandeliers. [[PUB](https://doi.org/10.1145/3564246.3585156)] [**`oth.`**]

### UAI
- Contrastive learning for supervised graph matching. [[PUB](https://proceedings.mlr.press/v216/ratnayaka23a.html)] [**`dep.`**] [**`oth.`**]

## 2022

### CVPR
- A variational Bayesian method for similarity learning in non-rigid image registration. [[PUB](https://doi.org/10.1109/CVPR52688.2022.00022)] [[CODE](https://github.com/dgrzech/learnsim)]
- Affine Medical Image Registration with Coarse-to-Fine Vision Transformer. [[PUB](https://doi.org/10.1109/CVPR52688.2022.02017)] [[CODE](https://github.com/cwmok/C2FViT)]
- Aladdin: Joint Atlas Building and Diffeomorphic Registration Learning with Pairwise Alignment. [[PUB](https://doi.org/10.1109/CVPR52688.2022.02012)] [[CODE](https://github.com/uncbiag/Aladdin)]
- Automatic Color Image Stitching Using Quaternion Rank-1 Alignment. [[PUB](https://doi.org/10.1109/CVPR52688.2022.01910)] [**`oth.`**]
- CamLiFlow: Bidirectional Camera-LiDAR Fusion for Joint Optical Flow and Scene Flow Estimation. [[PUB](https://doi.org/10.1109/CVPR52688.2022.00570)] [[CODE](https://github.com/MCG-NJU/CamLiFlow)]
- CLIMS: Cross Language Image Matching for Weakly Supervised Semantic Segmentation. [[PUB](https://doi.org/10.1109/CVPR52688.2022.00444)] [[CODE](https://github.com/CVI-SZU/CLIMS)]
- Coherent Point Drift Revisited for Non-rigid Shape Matching and Registration. [[PUB](https://doi.org/10.1109/CVPR52688.2022.00148)] [[CODE](https://github.com/AoxiangFan/GeneralizedCoherentPointDrift)]
- CRAFT: Cross-Attentional Flow Transformer for Robust Optical Flow. [[PUB](https://doi.org/10.1109/CVPR52688.2022.01708)] [[CODE](https://github.com/askerlee/craft)]
- Deep Equilibrium Optical Flow Estimation. [[PUB](https://doi.org/10.1109/CVPR52688.2022.00070)]
- Deep Rectangling for Image Stitching: A Learning Baseline. [[PUB](https://doi.org/10.1109/CVPR52688.2022.00565)]
- Deterministic Point Cloud Registration via Novel Transformation Decomposition. [[PUB](https://doi.org/10.1109/CVPR52688.2022.00624)] [**`pc.`**]
- DIP: Deep Inverse Patchmatch for High-Resolution Optical Flow. [[PUB](https://doi.org/10.1109/CVPR52688.2022.00872)]
- Geometric Structure Preserving Warp for Natural Image Stitching. [[PUB](https://doi.org/10.1109/CVPR52688.2022.00367)] [[CODE](https://github.com/flowerDuo/GES-GSP-Stitching)]
- Geometric Transformer for Fast and Robust Point Cloud Registration. [[PUB](https://doi.org/10.1109/CVPR52688.2022.01086)] [[CODE](https://github.com/qinzheng93/GeoTransformer)] [**`pc.`**] :fire:
- Global Matching with Overlapping Attention for Optical Flow Estimation. [[PUB](https://doi.org/10.1109/CVPR52688.2022.01707)] [[CODE](https://github.com/xiaofeng94/GMFlowNet)]
- Global-Aware Registration of Less-Overlap RGB-D Scans. [[PUB](https://doi.org/10.1109/CVPR52688.2022.00625)] [[CODE](https://github.com/2120171054/Global-Aware-Registration-of-Less-Overlap-RGB-D-Scans)]
- GMFlow: Learning Optical Flow via Global Matching. [[PUB](https://doi.org/10.1109/CVPR52688.2022.00795)] [[CODE](https://github.com/haofeixu/gmflow)]
- Imposing Consistency for Optical Flow Estimation. [[PUB](https://doi.org/10.1109/CVPR52688.2022.00318)]
- Learning Optical Flow with Kernel Patch Attention. [[PUB](https://doi.org/10.1109/CVPR52688.2022.00870)] [[CODE](https://github.com/megvii-research/KPAFlow)]
- Lepard: Learning partial point cloud matching in rigid and deformable scenes. [[PUB](https://ieeexplore.ieee.org/document/9878922)] [[CODE](https://github.com/rabbityl/lepard)]
- Matching Feature Sets for Few-Shot Image Classification. [[PUB](https://doi.org/10.1109/CVPR52688.2022.00881)] [**`dep.`**]
- MotionAug: Augmentation with Physical Correction for Human Motion Prediction. [[PUB](https://doi.org/10.1109/CVPR52688.2022.00632)] [[CODE](https://github.com/meaten/MotionAug)]
- Multi-instance Point Cloud Registration by Efficient Correspondence Clustering. [[PUB](https://doi.org/10.1109/CVPR52688.2022.00655)] [[CODE](https://github.com/Gilgamesh666666/Multi-instance-Point-Cloud-Registration-by-Efficient-Correspondence-Clustering)] [**`pc.`**]
- Negative-Aware Attention Framework for Image-Text Matching. [[PUB](https://doi.org/10.1109/CVPR52688.2022.01521)] [[CODE](https://github.com/CrossmodalGroup/NAAF)] [**`data.`**]
- NODEO: A Neural Ordinary Differential Equation Based Optimization Framework for Deformable Image Registration. [[PUB](https://doi.org/10.1109/CVPR52688.2022.02014)] [[CODE](https://github.com/yifannnwu/NODEO-DIR)]
- Noise Distribution Adaptive Self-Supervised Image Denoising using Tweedie Distribution and Score Matching. [[PUB](https://doi.org/10.1109/CVPR52688.2022.00205)]
- Optical Flow Estimation for Spiking Camera. [[PUB](https://doi.org/10.1109/CVPR52688.2022.01732)] [[CODE](https://github.com/Acnext/Optical-Flow-For-Spiking-Camera)]
- REGTR: End-to-end Point Cloud Correspondences with Transformers. [[PUB](https://arxiv.org/pdf/2203.14517v1.pdf)] [[CODE](https://github.com/yewzijian/RegTR)] [**`pc.`**]
- RFNet: Unsupervised Network for Mutually Reinforcing Multi-modal Image Registration and Fusion. [[PUB](https://doi.org/10.1109/CVPR52688.2022.01906)]
- SC2-PCR: A Second Order Spatial Compatibility for Efficient and Robust Point Cloud Registration. [[PUB](https://doi.org/10.1109/CVPR52688.2022.01287)] [[CODE](https://github.com/ZhiChen902/SC2-PCR)] [**`pc.`**]
- Topologically-Aware Deformation Fields for Single-View 3D Reconstruction. [[PUB](https://doi.org/10.1109/CVPR52688.2022.00159)]
- Topology-Preserving Shape Reconstruction and Registration via Neural Diffeomorphic Flow. [[PUB](https://doi.org/10.1109/CVPR52688.2022.02018)] [[CODE](https://github.com/Siwensun/Neural_Diffeomorphic_Flow--NDF)]
- Towards Understanding Adversarial Robustness of Optical Flow Networks. [[PUB](https://doi.org/10.1109/CVPR52688.2022.00871)] [[CODE](https://github.com/lmb-freiburg/understanding_flow_robustness)]

### ECCV
- 3D Room Layout Estimation from a Cubemap of Panorama Image via Deep Manhattan Hough Transform. [[PUB](https://doi.org/10.1007/978-3-031-19769-7_37)] [**`oth.`**]
- 3DG-STFM: 3D Geometric Guided Student-Teacher Feature Matching. [[PUB](https://link.springer.com/chapter/10.1007/978-3-031-19815-1_8)] [[CODE](https://github.com/Ryan-prime/3DG-STFM)]
- A Comparative Study of Graph Matching Algorithms in Computer Vision. [[PUB](https://link.springer.com/chapter/10.1007/978-3-031-20050-2_37)]
- A Perturbation-Constrained Adversarial Attack for Evaluating the Robustness of Optical Flow. [[PUB](https://doi.org/10.1007/978-3-031-20047-2_11)] [[CODE](https://github.com/cv-stuttgart/PCFA)] [**`oth.`**]
- ASpanFormer: Detector-Free Image Matching with Adaptive Span Transformer. [[PUB](https://doi.org/10.1007/978-3-031-19824-3_2)] [[CODE](https://github.com/apple/ml-aspanformer)]
- Bayesian Tracking of Video Graphs Using Joint Kalman Smoothing and Registration. [[PUB](https://doi.org/10.1007/978-3-031-19833-5_26)]
- CMT: Context-Matching-Guided Transformer for 3D Tracking in Point Clouds. [[PUB](https://link.springer.com/chapter/10.1007/978-3-031-20047-2_6)] [[CODE](https://github.com/jasongzy/CMT)]
- Complementing Brightness Constancy with Deep Networks for Optical Flow Prediction. [[PUB](https://doi.org/10.1007/978-3-031-19803-8_8)]
- CPO: Change Robust Panorama to Point Cloud Localization. [[PUB](https://doi.org/10.1007/978-3-031-20077-9_11)]
- Deep 360$\circ $ Optical Flow Estimation Based on Multi-projection Fusion. [[PUB](https://doi.org/10.1007/978-3-031-19833-5_20)]
- DFNet: Enhance Absolute Pose Regression with Direct Feature Matching. [[PUB](https://link.springer.com/chapter/10.1007/978-3-031-20080-9_1)] [[CODE](https://github.com/activevisionlab/dfnet)]
- DiffuseMorph: Unsupervised Deformable Image Registration Using Diffusion Model. [[PUB](https://doi.org/10.1007/978-3-031-19821-2_20)] [[CODE](https://github.com/diffusemorph/diffusemorph)]
- Disentangling Architecture and Training for Optical Flow. [[PUB](https://doi.org/10.1007/978-3-031-20047-2_10)] [**`oth.`**]
- Explaining Deepfake Detection by Analysing Image Matching. [[PUB](https://doi.org/10.1007/978-3-031-19781-9_2)] [[CODE](https://github.com/megvii-research/fst-matching)]
- FlowFormer: A Transformer Architecture for Optical Flow. [[PUB](https://doi.org/10.1007/978-3-031-19790-1_40)]
- Generating Natural Images with Direct Patch Distributions Matching. [[PUB](https://doi.org/10.1007/978-3-031-19790-1_33)] [[CODE](https://github.com/ariel415el/GPDM)] [**`nat.`**]
- Implicit field supervision for robust non-rigid shape matching. [[PUB](https://link.springer.com/chapter/10.1007/978-3-031-20062-5_20)] [[CODE](https://github.com/Sentient07/IFMatch)]
- Improving RGB-D Point Cloud Registration by Learning Multi-scale Local Linear Transformation. [[PUB](https://doi.org/10.1007/978-3-031-19824-3_11)] [[CODE](https://github.com/514DNA/LLT)] [**`pc.`**]
- Is Geometry Enough for Matching in Visual Localization?. [[PUB](https://link.springer.com/chapter/10.1007/978-3-031-20080-9_24)]
- Learning-Based Point Cloud Registration for 6D Object Pose Estimation in the Real World. [[PUB](https://doi.org/10.1007/978-3-031-19769-7_2)] [**`pc.`**]
- Optical Flow Training Under Limited Label Budget via Active Learning. [[PUB](https://doi.org/10.1007/978-3-031-20047-2_24)] [**`oth.`**]
- PCR-CG: Point Cloud Registration via Deep Explicit Color and Geometry. [[PUB](https://doi.org/10.1007/978-3-031-20080-9_26)] [[CODE](https://github.com/Gardlin/PCR-CG)]
- PointCLM: A Contrastive Learning-based Framework for Multi-instance Point Cloud Registration. [[PUB](https://doi.org/10.1007/978-3-031-20077-9_35)] [[CODE](https://github.com/phdymz/PointCLM)] [**`pc.`**]
- RealFlow: EM-Based Realistic Optical Flow Dataset Generation from Videos. [[PUB](https://doi.org/10.1007/978-3-031-19800-7_17)] [[CODE](https://github.com/megvii-research/RealFlow)]
- Registration based Few-Shot Anomaly Detection. [[PUB](https://doi.org/10.1007/978-3-031-20053-3_18)] [[CODE](https://github.com/mediabrain-sjtu/regad)]
- Secrets of Event-Based Optical Flow. [[PUB](https://doi.org/10.1007/978-3-031-19797-0_36)] [[CODE](https://github.com/tub-rip/event_based_optical_flow)]
- Self-supervised Learning of Visual Graph Matching. [[PUB](https://link.springer.com/chapter/10.1007/978-3-031-20050-2_22)]
- Semi-Supervised Keypoint Detector and Descriptor for Retinal Image Matching. [[PUB](https://doi.org/10.1007/978-3-031-19803-8_35)] [[CODE](https://github.com/ruc-aimc-lab/superretina)]
- Semi-supervised Learning of Optical Flow by Flow Supervisor. [[PUB](https://doi.org/10.1007/978-3-031-19833-5_18)]
- SuperLine3D: Self-supervised Line Segmentation and Description for LiDAR Point Cloud. [[PUB](https://link.springer.com/chapter/10.1007/978-3-031-20077-9_16)] [[CODE](https://github.com/zxrzju/SuperLine3D)] [**`pc.`**]
- Unitail: Detecting, Reading, and Matching in Retail Scene. [[PUB](https://link.springer.com/chapter/10.1007/978-3-031-20071-7_41)]
- Unsupervised Deep Multi-shape Matching. [[PUB](https://link.springer.com/chapter/10.1007/978-3-031-20062-5_4)] [[CODE](https://github.com/dongliangcao/Unsupervised-Deep-Multi-Shape-Matching)]
- Video Interpolation by Event-Driven Anisotropic Adjustment of Optical Flow. [[PUB](https://doi.org/10.1007/978-3-031-20071-7_16)]
- Weakly-Supervised Stitching Network for Real-World Panoramic Image Generation. [[PUB](https://doi.org/10.1007/978-3-031-19787-1_4)] [**`oth.`**]

### NeurIPS
- CageNeRF: Cage-based Neural Radiance Field for Generalized 3D Deformation and Animation. [[PUB](http://papers.nips.cc/paper_files/paper/2022/hash/cb78e6b5246b03e0b82b4acc8b11cc21-Abstract-Conference.html)] [**`dep.`**]
- FlyView: a bio-informed optical flow truth dataset for visual navigation using panoramic stereo vision. [[PUB](http://papers.nips.cc/paper_files/paper/2022/hash/b4005da5affc3ba527dcb992495ecd20-Abstract-Datasets_and_Benchmarks.html)]
- Learning Optical Flow from Continuous Spike Streams. [[PUB](http://papers.nips.cc/paper_files/paper/2022/hash/33951c28630e48c441cb59db356f2037-Abstract-Conference.html)] [[CODE](https://github.com/ruizhao26/Spike2Flow)]
- MACK: Multimodal Aligned Conceptual Knowledge for Unpaired Image-text Matching. [[PUB](http://papers.nips.cc/paper_files/paper/2022/hash/3379ce104189b72d5f7baaa03ae81329-Abstract-Conference.html)]
- Non-rigid Point Cloud Registration with Neural Deformation Pyramid. [[PUB](https://arxiv.org/pdf/2205.12796.pdf)] [[CODE](https://github.com/rabbityl/DeformationPyramid)] [**`pc.`**]
- One-Inlier is First: Towards Efficient Position Encoding for Point Cloud Registration. [[PUB](https://proceedings.neurips.cc//paper_files/paper/2022/hash/2e163450c1ae3167832971e6da29f38d-Abstract-Conference.html)]
- Reduced Representation of Deformation Fields for Effective Non-rigid Shape Matching. [[PUB](http://papers.nips.cc/paper_files/paper/2022/hash/43d1d3bdd92204c96fa4ac3c578f6a33-Abstract-Conference.html)] [[CODE](https://github.com/Sentient07/DeformationBasis)]
- SKFlow: Learning Optical Flow with Super Kernels. [[PUB](http://papers.nips.cc/paper_files/paper/2022/hash/4990dad2c1696224de42573d0222554a-Abstract-Conference.html)] [**`oth.`**]

### ICLR
- Partial Wasserstein Adversarial Network for Non-rigid Point Set Registration. [[PUB](https://arxiv.org/pdf/2203.02227.pdf)]

### AAAI
- Deep Confidence Guided Distance for 3D Partial Shape Registration. [[PUB](https://doi.org/10.1609/aaai.v36i1.19951)]
- DeTarNet: Decoupling Translation and Rotation by Siamese Network for Point Cloud Registration. [[PUB](https://doi.org/10.1609/aaai.v36i1.19917)] [[CODE](https://github.com/ZhiChen902/DetarNet)] [**`pc.`**]
- End-to-End Learning the Partial Permutation Matrix for Robust 3D Point Cloud Registration. [[PUB](https://doi.org/10.1609/aaai.v36i3.20250)] [**`pc.`**]
- FINet: Dual Branches Feature Interaction for Partial-to-Partial Point Cloud Registration. [[PUB](https://doi.org/10.1609/aaai.v36i3.20189)] [[CODE](https://github.com/MegEngine/FINet)] [**`pc.`**]
- Joint Deep Multi-Graph Matching and 3D Geometry Learning from Inhomogeneous 2D Image Collections. [[PUB](https://doi.org/10.1609/aaai.v36i3.20220)]
- Learning Optical Flow with Adaptive Graph Reasoning. [[PUB](https://doi.org/10.1609/aaai.v36i2.20083)] [[CODE](https://github.com/megvii-research/AGFlow)] [**`oth.`**]
- Learning Temporally and Semantically Consistent Unpaired Video-to-Video Translation through Pseudo-Supervision from Synthetic Optical Flow. [[PUB](https://doi.org/10.1609/aaai.v36i3.20148)] [[CODE](https://github.com/wangkaihong/Unsup_Recycle_GAN/)] [**`oth.`**]
- Promoting Single-Modal Optical Flow Network for Diverse Cross-Modal Flow Estimation. [[PUB](https://doi.org/10.1609/aaai.v36i3.20268)]
- Reliable Inlier Evaluation for Unsupervised Point Cloud Registration. [[PUB](https://doi.org/10.1609/aaai.v36i2.20117)] [[CODE](https://github.com/supersyq/rienet)] [**`pc.`**]
- Show Your Faith: Cross-Modal Confidence-Aware Network for Image-Text Matching. [[PUB](https://doi.org/10.1609/aaai.v36i3.20235)] [**`data.`**]
- Spatio-Temporal Recurrent Networks for Event-Based Optical Flow Estimation. [[PUB](https://doi.org/10.1609/aaai.v36i1.19931)]
- Stochastic Planner-Actor-Critic for Unsupervised Deformable Image Registration. [[PUB](https://doi.org/10.1609/aaai.v36i2.20086)] [[CODE](https://github.com/Algolzw/SPAC-Deformable-Registration)] [**`medi.`**]

### IJCAI
- Targeted Multimodal Sentiment Classification based on Coarse-to-Fine Grained Image-Target Matching. [[PUB](https://doi.org/10.24963/ijcai.2022/622)] [**`data.`**]
- Unsupervised Misaligned Infrared and Visible Image Fusion via Cross-Modality Image Generation and Registration. [[PUB](https://doi.org/10.24963/ijcai.2022/487)] [**`dep.`**]
- Unsupervised Multi-Modal Medical Image Registration via Discriminator-Free Image-to-Image Translation. [[PUB](https://doi.org/10.24963/ijcai.2022/117)] [[CODE](https://github.com/heyblackC/DFMIR)] [**`medi.`**]

### TPAMI
- A Practical $O(N2)$O(N2) Outlier Removal Method for Correspondence-Based Point Cloud Registration. [[PUB](https://doi.org/10.1109/TPAMI.2021.3065021)] [**`pc.`**]
- Enhancement-Registration-Homogenization (ERH): A Comprehensive Underwater Visual Reconstruction Paradigm. [[PUB](https://doi.org/10.1109/TPAMI.2021.3097804)]
- Fast and Robust Iterative Closest Point. [[PUB](https://doi.org/10.1109/TPAMI.2021.3054619)]
- Few-Shot Image and Sentence Matching via Aligned Cross-Modal Memory. [[PUB](https://doi.org/10.1109/TPAMI.2021.3052490)] [**`data.`**]
- Geometry-Guided Street-View Panorama Synthesis From Satellite Imagery. [[PUB](https://doi.org/10.1109/TPAMI.2022.3140750)]
- How Do Neural Networks Estimate Optical Flow? A Neuropsychology-Inspired Study. [[PUB](https://doi.org/10.1109/TPAMI.2021.3083538)]
- Joint Detection and Matching of Feature Points in Multimodal Images. [[PUB](https://doi.org/10.1109/TPAMI.2021.3092289)] [**`dep.`**]
- Learning by Distillation: A Self-Supervised Learning Framework for Optical Flow Estimation. [[PUB](https://doi.org/10.1109/TPAMI.2021.3085525)] [[CODE](https://github.com/ppliuboy/DistillFlow)]
- Learning Deformable Image Registration From Optimization: Perspective, Modules, Bilevel Training and Beyond. [[PUB](https://doi.org/10.1109/TPAMI.2021.3115825)]
- Optical Flow in the Dark. [[PUB](https://doi.org/10.1109/TPAMI.2021.3130302)]
- SymReg-GAN: Symmetric Image Registration With Generative Adversarial Networks. [[PUB](https://doi.org/10.1109/TPAMI.2021.3083543)]

### IJCV
- Matching Visual Features to Hierarchical Semantic Topics for Image Paragraph Captioning. [[PUB](https://doi.org/10.1007/s11263-022-01624-6)] [**`dep.`**]
- Spatially-Consistent Feature Matching and Learning for Heritage Image Analysis. [[PUB](https://doi.org/10.1007/s11263-022-01576-x)]
- Subspace-PnP: A Geometric Constraint Loss for Mutual Assistance of Depth and Optical Flow Estimation. [[PUB](https://doi.org/10.1007/s11263-022-01652-2)] [**`oth.`**]

### TMI
- 3D Lightweight Network for Simultaneous Registration and Segmentation of Organs-at-Risk in CT Images of Head and Neck Cancer. [[PUB](https://doi.org/10.1109/TMI.2021.3128408)]
- A Robust Edge-Preserving Stereo Matching Method for Laparoscopic Images. [[PUB](https://doi.org/10.1109/TMI.2022.3147414)]
- CAR-Net: A Deep Learning-Based Deformation Model for 3D/2D Coronary Artery Registration. [[PUB](https://doi.org/10.1109/TMI.2022.3168786)]
- Correction of Motion Artifacts in Dark-Field Radiography of the Human Chest. [[PUB](https://doi.org/10.1109/TMI.2021.3126492)] [**`medi.`**]
- Cross-Modality Image Registration Using a Training-Time Privileged Third Modality. [[PUB](https://doi.org/10.1109/TMI.2022.3187873)]
- Deep Diffusion MRI Registration (DDMReg): A Deep Learning Method for Diffusion MRI Registration. [[PUB](https://doi.org/10.1109/TMI.2021.3139507)]
- Image-to-Graph Convolutional Network for 2D/3D Deformable Model Registration of Low-Contrast Organs. [[PUB](https://doi.org/10.1109/TMI.2022.3194517)] [**`medi.`**]
- Joint Progressive and Coarse-to-Fine Registration of Brain MRI via Deformation Field Integration and Non-Rigid Feature Fusion. [[PUB](https://doi.org/10.1109/TMI.2022.3170879)]
- Learning a Model-Driven Variational Network for Deformable Image Registration. [[PUB](https://doi.org/10.1109/TMI.2021.3108881)]
- Light-Weight Deformable Registration Using Adversarial Learning With Distilling Knowledge. [[PUB](https://doi.org/10.1109/TMI.2022.3141013)] [[CODE](https://github.com/aioz-ai/LDR_ALDK)]
- One Shot PACS: Patient Specific Anatomic Context and Shape Prior Aware Recurrent Registration-Segmentation of Longitudinal Thoracic Cone Beam CTs. [[PUB](https://doi.org/10.1109/TMI.2022.3154934)]
- Radiomic Deformation and Textural Heterogeneity (R-DepTH) Descriptor to Characterize Tumor Field Effect: Application to Survival Prediction in Glioblastoma. [[PUB](https://doi.org/10.1109/TMI.2022.3148780)]
- Recurrent Tissue-Aware Network for Deformable Registration of Infant Brain MR Images. [[PUB](https://doi.org/10.1109/TMI.2021.3137280)] [[CODE](https://github.com/Barnonewdm/ACTA-Reg-Net)]
- SynthMorph: Learning Contrast-Invariant Registration Without Acquired Images. [[PUB](https://doi.org/10.1109/TMI.2021.3116879)]
- Unsupervised Histological Image Registration Using Structural Feature Guided Convolutional Neural Network. [[PUB](https://doi.org/10.1109/TMI.2022.3164088)]

### MIA
- Atlas-ISTN: Joint segmentation, registration and atlas construction with image-and-spatial transformer networks. [[PUB](https://doi.org/10.1016/j.media.2022.102383)] [**`medi.`**]
- Automated anatomical labeling of a topologically variant abdominal arterial system via probabilistic hypergraph matching. [[PUB](https://doi.org/10.1016/j.media.2021.102249)]
- Cross-modal attention for multi-modal image registration. [[PUB](https://doi.org/10.1016/j.media.2022.102612)] [[CODE](https://github.com/DIAL-RPI/Attention-Reg)]
- Deformable MR-CT image registration using an unsupervised, dual-channel network for neurosurgical guidance. [[PUB](https://doi.org/10.1016/j.media.2021.102292)] [**`medi.`**]
- Dual-stream pyramid registration network. [[PUB](https://doi.org/10.1016/j.media.2022.102379)] [[Unofficial code](https://github.com/olddriverjinx/reimplemention-of-dual-prnet)] [**`medi.`**]
- Estimating medical image registration error and confidence: A taxonomy and scoping review. [[PUB](https://doi.org/10.1016/j.media.2022.102531)]
- Inter-subject registration-based one-shot segmentation with alternating union network for cardiac MRI images. [[PUB](https://doi.org/10.1016/j.media.2022.102455)]
- Learning residual motion correction for fast and robust 3D multiparametric MRI. [[PUB](https://doi.org/10.1016/j.media.2022.102387)]
- PLOSL: Population learning followed by one shot learning pulmonary image registration using tissue volume preserving and vesselness constraints. [[PUB](https://doi.org/10.1016/j.media.2022.102434)]
- Robust joint registration of multiple stains and MRI for multimodal 3D histology reconstruction: Application to the Allen human brain atlas. [[PUB](https://doi.org/10.1016/j.media.2021.102265)] [[CODE](https://github.com/acasamitjana/3dhirest)] [**`medi.`**]
- SAFRON: Stitching Across the Frontier Network for Generating Colorectal Cancer Histology Images. [[PUB](https://doi.org/10.1016/j.media.2021.102337)]
- SCPM-Net: An anchor-free 3D lung nodule detection network using sphere representation and center points matching. [[PUB](https://doi.org/10.1016/j.media.2021.102287)] [[CODE](https://github.com/HiLab-git/SCPM-Net)]
- TransMorph: Transformer for unsupervised medical image registration. [[PUB](https://doi.org/10.1016/j.media.2022.102615)]
- Unsupervised inter-frame motion correction for whole-body dynamic PET using convolutional long short-term memory in a convolutional neural network. [[PUB](https://doi.org/10.1016/j.media.2022.102524)]
- ⊥-loss: A symmetric loss function for magnetic resonance imaging reconstruction and image registration with deep learning. [[PUB](https://doi.org/10.1016/j.media.2022.102509)]

### MICCAI
- A Deep-Discrete Learning Framework for Spherical Surface Registration. [[PUB](https://doi.org/10.1007/978-3-031-16446-0_12)]
- A Spatiotemporal Model for Precise and Efficient Fully-Automatic 3D Motion Correction in OCT. [[PUB](https://doi.org/10.1007/978-3-031-16434-7_50)]
- Adapting the Mean Teacher for Keypoint-Based Lung Registration Under Geometric Domain Shifts. [[PUB](https://doi.org/10.1007/978-3-031-16446-0_27)] [[CODE](https://github.com/multimodallearning/registration-da-mean-teacher)]
- AdaTriplet: Adaptive Gradient Triplet Loss with Automatic Margin Learning for Forensic Medical Image Matching. [[PUB](https://doi.org/10.1007/978-3-031-16452-1_69)] [[CODE](https://github.com/Oulu-IMEDS/AdaTriplet)]
- An Optimal Control Problem for Elastic Registration and Force Estimation in Augmented Surgery. [[PUB](https://doi.org/10.1007/978-3-031-16449-1_8)]
- Autofocusing+: Noise-Resilient Motion Correction in Magnetic Resonance Imaging. [[PUB](https://doi.org/10.1007/978-3-031-16446-0_35)]
- Collaborative Quantization Embeddings for Intra-subject Prostate MR Image Registration. [[PUB](https://doi.org/10.1007/978-3-031-16446-0_23)]
- ContraReg: Contrastive Learning of Multi-modality Unsupervised Deformable Image Registration. [[PUB](https://doi.org/10.1007/978-3-031-16446-0_7)]
- Deformer: Towards Displacement Field Learning for Unsupervised Medical Image Registration. [[PUB](https://doi.org/10.1007/978-3-031-16446-0_14)]
- Double-Uncertainty Guided Spatial and Temporal Consistency Regularization Weighting for Learning-Based Abdominal Registration. [[PUB](https://doi.org/10.1007/978-3-031-16446-0_2)]
- DSP-Net: Deeply-Supervised Pseudo-Siamese Network for Dynamic Angiographic Image Matching. [[PUB](https://doi.org/10.1007/978-3-031-16449-1_5)]
- DSR: Direct Simultaneous Registration for Multiple 3D Images. [[PUB](https://doi.org/10.1007/978-3-031-16446-0_10)]
- Dual-Branch Squeeze-Fusion-Excitation Module for Cross-Modality Registration of Cardiac SPECT and CT. [[PUB](https://doi.org/10.1007/978-3-031-16446-0_5)]
- Electron Microscope Image Registration Using Laplacian Sharpening Transformer U-Net. [[PUB](https://doi.org/10.1007/978-3-031-16446-0_30)]
- Embedding Gradient-Based Optimization in Image Registration Networks. [[PUB](https://doi.org/10.1007/978-3-031-16446-0_6)]
- End-to-End Multi-Slice-to-Volume Concurrent Registration and Multimodal Generation. [[PUB](https://doi.org/10.1007/978-3-031-16446-0_15)]
- FSE Compensated Motion Correction for MRI Using Data Driven Methods. [[PUB](https://doi.org/10.1007/978-3-031-16446-0_67)]
- Global Multi-modal 2D/3D Registration via Local Descriptors Learning. [[PUB](https://doi.org/10.1007/978-3-031-16446-0_26)]
- Learning Iterative Optimisation for Deformable Image Registration of Lung CT with Recurrent Convolutional Networks. [[PUB](https://doi.org/10.1007/978-3-031-16446-0_29)] [**`medi.`**]
- Learning-Based US-MR Liver Image Registration with Spatial Priors. [[PUB](https://doi.org/10.1007/978-3-031-16446-0_17)]
- LiftReg: Limited Angle 2D/3D Deformable Registration. [[PUB](https://doi.org/10.1007/978-3-031-16446-0_20)]
- MCP-Net: Inter-frame Motion Correction with Patlak Regularization for Whole-body Dynamic PET. [[PUB](https://doi.org/10.1007/978-3-031-16440-8_16)] [[CODE](https://github.com/gxq1998/MCP-Net)]
- Multi-modal Retinal Image Registration Using a Keypoint-Based Vessel Structure Aligning Network. [[PUB](https://doi.org/10.1007/978-3-031-16446-0_11)]
- Non-iterative Coarse-to-Fine Registration Based on Single-Pass Deep Cumulative Learning. [[PUB](https://doi.org/10.1007/978-3-031-16446-0_9)] [CODE](https://github.com/MungoMeng/Registration-NICE-Trans)
- On the Dataset Quality Control for Image Registration Evaluation. [[PUB](https://doi.org/10.1007/978-3-031-16446-0_4)]
- Spatio-Temporal Motion Correction and Iterative Reconstruction of In-Utero Fetal fMRI. [[PUB](https://doi.org/10.1007/978-3-031-16446-0_57)] [**`medi.`**]
- Supervised Deep Learning for Head Motion Correction in PET. [[PUB](https://doi.org/10.1007/978-3-031-16440-8_19)] [[CODE](https://github.com/OnofreyLab/dl-hmc_miccai2022)]
- SVoRT: Iterative Transformer for Slice-to-Volume Registration in Fetal Brain MRI. [[PUB](https://doi.org/10.1007/978-3-031-16446-0_1)]
- Swin-VoxelMorph: A Symmetric Unsupervised Learning Model for Deformable Medical Image Registration Using Swin Transformer. [[PUB](https://doi.org/10.1007/978-3-031-16446-0_8)]
- Unsupervised Deformable Image Registration with Absent Correspondences in Pre-operative and Post-recurrence Brain Tumor MRI Scans. [[PUB](https://doi.org/10.1007/978-3-031-16446-0_3)] [[CODE](https://github.com/cwmok/DIRAC)]
- Vol2Flow: Segment 3D Volumes Using a Sequence of Registration Flows. [[PUB](https://doi.org/10.1007/978-3-031-16440-8_58)] [**`medi.`**]
- Weakly-Supervised Biomechanically-Constrained CT/MRI Registration of the Spine. [[PUB](https://doi.org/10.1007/978-3-031-16446-0_22)]
- XMorpher: Full Transformer for Deformable Medical Image Registration via Cross Attention. [[PUB](https://doi.org/10.1007/978-3-031-16446-0_21)]

### JBHI
- Brain MR Atlas Construction Using Symmetric Deep Neural Inpainting. [[PUB](https://doi.org/10.1109/JBHI.2022.3149754)]
- Cross-Modality Multi-Atlas Segmentation via Deep Registration and Label Fusion. [[PUB](https://doi.org/10.1109/JBHI.2022.3149114)] [[CODE](https://github.com/NanYoMy/cmmas)]
- Few-Shot Learning for Deformable Medical Image Registration With Perception-Correspondence Decoupling and Reverse Teaching. [[PUB](https://doi.org/10.1109/JBHI.2021.3095409)]
- Improved Segmentation of Echocardiography With Orientation-Congruency of Optical Flow and Motion-Enhanced Segmentation. [[PUB](https://doi.org/10.1109/JBHI.2022.3221429)] [**`oth.`**]
- Joint Deformable Image Registration and ADC Map Regularization: Application to DWI-Based Lymphoma Classification. [[PUB](https://doi.org/10.1109/JBHI.2022.3156009)]
- Recursive Decomposition Network for Deformable Image Registration. [[PUB](https://doi.org/10.1109/JBHI.2022.3189696)]
- Unsupervised Cross-Modality Domain Adaptation Network for X-Ray to CT Registration. [[PUB](https://doi.org/10.1109/JBHI.2021.3135890)]

### MM
- Beyond Geo-localization: Fine-grained Orientation of Street-view Images by Cross-view Matching with Satellite Imagery. [[PUB](https://doi.org/10.1145/3503161.3548102)]
- Facial Expression Spotting Based on Optical Flow Features. [[PUB](https://doi.org/10.1145/3503161.3551608)]
- Finding the Host from the Lesion by Iteratively Mining the Registration Graph. [[PUB](https://doi.org/10.1145/3503161.3548192)]
- Image-Text Matching with Fine-Grained Relational Dependency and Bidirectional Attention-Based Generative Networks. [[PUB](https://doi.org/10.1145/3503161.3548058)] [**`dep.`**]
- Multi-Level Region Matching for Fine-Grained Sketch-Based Image Retrieval. [[PUB](https://doi.org/10.1145/3503161.3548147)] [**`dep.`**]
- MVLayoutNet: 3D Layout Reconstruction with Multi-view Panoramas. [[PUB](https://doi.org/10.1145/3503161.3548071)]
- Point to Rectangle Matching for Image Text Retrieval. [[PUB](https://doi.org/10.1145/3503161.3548237)] [**`dep.`**]
- Rethinking Optical Flow Methods for Micro-Expression Spotting. [[PUB](https://doi.org/10.1145/3503161.3551602)] [**`oth.`**]
- Synthesizing Counterfactual Samples for Effective Image-Text Matching. [[PUB](https://doi.org/10.1145/3503161.3547814)] [[CODE](https://github.com/weihao20/cfm)]
- Towards All Weather and Unobstructed Multi-Spectral Image Stitching: Algorithm and Benchmark. [[PUB](https://doi.org/10.1145/3503161.3547966)]
- You Only Hypothesize Once: Point Cloud Registration with Rotation-equivariant Descriptors. [[PUB](https://doi.org/10.1145/3503161.3548023)] [[CODE](https://github.com/HpWang-whu/YOHO)]

### TIP
- GraphReg: Dynamical Point Cloud Registration with Geometry-aware Graph Signal Processing. [[PUB](https://arxiv.org/pdf/2302.01109.pdf)] [[CODE](https://github.com/zikai1/GraphReg)]

### TVCG
- WSDesc: Weakly Supervised 3D Local Descriptor Learning for Point Cloud Registration. [[PUB](https://arxiv.org/pdf/2108.02740.pdf)] [[CODE](https://github.com/craigleili/WSDesc)]

### RAL
- GraffMatch: Global Matching of 3D Lines and Planes for Wide Baseline LiDAR Registration. [[PUB](https://arxiv.org/pdf/2212.12745.pdf)]

### SIGGRAPH
- ImLoveNet: Misaligned Image-supported Registration Network for Low-overlap Point Cloud Pairs. [[PUB](https://arxiv.org/pdf/2207.00826.pdf)]

### COLING
- Multi-Stage Framework with Refinement Based Point Set Registration for Unsupervised Bi-Lingual Word Alignment. [[PUB](https://aclanthology.org/2022.coling-1.92)] [**`pc.`**]

### EMNLP
- Cross-stitching Text and Knowledge Graph Encoders for Distantly Supervised Relation Extraction. [[PUB](https://doi.org/10.18653/v1/2022.emnlp-main.467)] [**`oth.`**]

### KDD
- Dense Feature Tracking of Atmospheric Winds with Deep Optical Flow. [[PUB](https://doi.org/10.1145/3534678.3539345)] [**`rs.`**] [**`dep.`**] [**`oth.`**]
- ERNet: Unsupervised Collective Extraction and Registration in Neuroimaging Data. [[PUB](https://doi.org/10.1145/3534678.3539227)]
- Quantifying and Reducing Registration Uncertainty of Spatial Vector Labels on Earth Imagery. [[PUB](https://doi.org/10.1145/3534678.3539410)]

### MOBICOM
- Mask does not matter: anti-spoofing face authentication using mmWave without on-site registration. [[PUB](https://doi.org/10.1145/3495243.3560515)]

### TPDS
- Work-Stealing Prefix Scan: Addressing Load Imbalance in Large-Scale Image Registration. [[PUB](https://doi.org/10.1109/TPDS.2021.3095230)] [**`medi.`**]

## 2021

### CVPR
- AutoFlow: Learning a Better Training Set for Optical Flow. [[PUB](https://openaccess.thecvf.com/content/CVPR2021/html/Sun_AutoFlow_Learning_a_Better_Training_Set_for_Optical_Flow_CVPR_2021_paper.html)]
- Camera-Space Hand Mesh Recovery via Semantic Aggregation and Adaptive 2D-1D Registration. [[PUB](https://openaccess.thecvf.com/content/CVPR2021/html/Chen_Camera-Space_Hand_Mesh_Recovery_via_Semantic_Aggregation_and_Adaptive_2D-1D_CVPR_2021_paper.html)]
- Co-Attention for Conditioned Image Matching. [[PUB](https://openaccess.thecvf.com/content/CVPR2021/html/Wiles_Co-Attention_for_Conditioned_Image_Matching_CVPR_2021_paper.html)]
- DeepI2P: Image-to-Point Cloud Registration via Deep Classification. [[PUB](https://arxiv.org/abs/2104.03501)] [[CODE](https://github.com/lijx10/DeepI2P)] [**`pc.`**] :fire:
- Discrete-Continuous Action Space Policy Gradient-Based Attention for Image-Text Matching. [[PUB](https://openaccess.thecvf.com/content/CVPR2021/html/Yan_Discrete-Continuous_Action_Space_Policy_Gradient-Based_Attention_for_Image-Text_Matching_CVPR_2021_paper.html)]
- EffiScene: Efficient Per-Pixel Rigidity Inference for Unsupervised Joint Learning of Optical Flow, Depth, Camera Pose and Motion Segmentation. [[PUB](https://openaccess.thecvf.com/content/CVPR2021/html/Jiao_EffiScene_Efficient_Per-Pixel_Rigidity_Inference_for_Unsupervised_Joint_Learning_of_CVPR_2021_paper.html)]
- Feature-Level Collaboration: Joint Unsupervised Learning of Optical Flow, Stereo Depth and Camera Motion. [[PUB](https://openaccess.thecvf.com/content/CVPR2021/html/Chi_Feature-Level_Collaboration_Joint_Unsupervised_Learning_of_Optical_Flow_Stereo_Depth_CVPR_2021_paper.html)]
- Indoor Panorama Planar 3D Reconstruction via Divide and Conquer. [[PUB](https://openaccess.thecvf.com/content/CVPR2021/html/Sun_Indoor_Panorama_Planar_3D_Reconstruction_via_Divide_and_Conquer_CVPR_2021_paper.html)]
- Learning Optical Flow From a Few Matches. [[PUB](https://openaccess.thecvf.com/content/CVPR2021/html/Jiang_Learning_Optical_Flow_From_a_Few_Matches_CVPR_2021_paper.html)]
- Learning Optical Flow From Still Images. [[PUB](https://openaccess.thecvf.com/content/CVPR2021/html/Aleotti_Learning_Optical_Flow_From_Still_Images_CVPR_2021_paper.html)]
- Learning-Based Image Registration With Meta-Regularization. [[PUB](https://openaccess.thecvf.com/content/CVPR2021/html/Safadi_Learning-Based_Image_Registration_With_Meta-Regularization_CVPR_2021_paper.html)]
- Leveraging Line-Point Consistence To Preserve Structures for Wide Parallax Image Stitching. [[PUB](https://openaccess.thecvf.com/content/CVPR2021/html/Jia_Leveraging_Line-Point_Consistence_To_Preserve_Structures_for_Wide_Parallax_Image_CVPR_2021_paper.html)] [[CODE](https://github.com/dut-media-lab/Image-Stitching)] [**`oth.`**]
- Locally Aware Piecewise Transformation Fields for 3D Human Mesh Registration. [[PUB](https://openaccess.thecvf.com/content/CVPR2021/html/Wang_Locally_Aware_Piecewise_Transformation_Fields_for_3D_Human_Mesh_Registration_CVPR_2021_paper.html)]
- MASA-SR: Matching Acceleration and Spatial Adaptation for Reference-Based Image Super-Resolution. [[PUB](https://openaccess.thecvf.com/content/CVPR2021/html/Lu_MASA-SR_Matching_Acceleration_and_Spatial_Adaptation_for_Reference-Based_Image_Super-Resolution_CVPR_2021_paper.html)]
- PointDSC: Robust Point Cloud Registration using Deep Spatial Consistency. [[PUB](https://arxiv.org/abs/2103.05465)] [**`pc.`**]
- PointNetLK Revisited. [[PUB](https://arxiv.org/pdf/2008.09527.pdf)] [[CODE](https://github.com/Lilac-Lee/PointNetLK_Revisited)] [**`pc.`**]
- PREDATOR: Registration of 3D Point Clouds with Low Overlap. [[PUB](https://arxiv.org/pdf/2011.13005.pdf)] [[code-pytorch](https://github.com/ShengyuH/OverlapPredator)] [**`pc.`**] :fire:
- ReAgent: Point Cloud Registration using Imitation and Reinforcement Learning. [[PUB](https://arxiv.org/abs/2103.15231)] [**`pc.`**]
- Recurrent Multi-View Alignment Network for Unsupervised Surface Registration. [[PUB](https://openaccess.thecvf.com/content/CVPR2021/html/Feng_Recurrent_Multi-View_Alignment_Network_for_Unsupervised_Surface_Registration_CVPR_2021_paper.html)]
- RPSRNet: End-to-End Trainable Rigid Point Set Registration Network Using Barnes-Hut 2D-Tree Representation. [[PUB](https://openaccess.thecvf.com/content/CVPR2021/html/Ali_RPSRNet_End-to-End_Trainable_Rigid_Point_Set_Registration_Network_Using_Barnes-Hut_CVPR_2021_paper.html)]
- Spatiotemporal Registration for Event-Based Visual Odometry. [[PUB](https://openaccess.thecvf.com/content/CVPR2021/html/Liu_Spatiotemporal_Registration_for_Event-Based_Visual_Odometry_CVPR_2021_paper.html)]
- SpinNet: Learning a General Surface Descriptor for 3D Point Cloud Registration. [[PUB](https://github.com/QingyongHu/SpinNet)] [[code-pytorch](https://github.com/QingyongHu/SpinNet)] [**`pc.`**] :fire:
- UnsupervisedR&amp;R: Unsupervised Point Cloud Registration via Differentiable Rendering. [[PUB](https://openaccess.thecvf.com/content/CVPR2021/html/Banani_UnsupervisedRR_Unsupervised_Point_Cloud_Registration_via_Differentiable_Rendering_CVPR_2021_paper.html)]
- UnsupervisedR&R: Unsupervised Point Cloud Registration via Differentiable Rendering. [[PUB](https://openaccess.thecvf.com/content/CVPR2021/papers/Banani_UnsupervisedRR_Unsupervised_Point_Cloud_Registration_via_Differentiable_Rendering_CVPR_2021_paper.pdf)] [**`pc.`**]
- UPFlow: Upsampling Pyramid for Unsupervised Optical Flow Learning. [[PUB](https://openaccess.thecvf.com/content/CVPR2021/html/Luo_UPFlow_Upsampling_Pyramid_for_Unsupervised_Optical_Flow_Learning_CVPR_2021_paper.html)]
- Zillow Indoor Dataset: Annotated Floor Plans With 360deg Panoramas and 3D Room Layouts. [[PUB](https://openaccess.thecvf.com/content/CVPR2021/html/Cruz_Zillow_Indoor_Dataset_Annotated_Floor_Plans_With_360deg_Panoramas_and_CVPR_2021_paper.html)]

### ICCV
- (Just) A Spoonful of Refinements Helps the Registration Error Go Down. [[PUB](https://doi.org/10.1109/ICCV48922.2021.00605)] [**`pc.`**]
- A Robust Loss for Point Cloud Registration. [[PUB](https://doi.org/10.1109/ICCV48922.2021.00608)] [**`pc.`**]
- COTR: Correspondence Transformer for Matching Across Images. [[PUB](https://doi.org/10.1109/ICCV48922.2021.00615)]
- Deep Hough Voting for Robust Global Registration. [[PUB](https://doi.org/10.1109/ICCV48922.2021.01569)] [**`pc.`**]
- DeepPRO: Deep Partial Point Cloud Registration of Objects. [[PUB](https://doi.org/10.1109/ICCV48922.2021.00563)] [**`pc.`**]
- Distinctiveness oriented Positional Equilibrium for Point Cloud Registration. [[PUB](https://doi.org/10.1109/ICCV48922.2021.00544)] [**`pc.`**]
- Feature Interactive Representation for Point Cloud Registration. [[PUB](https://doi.org/10.1109/ICCV48922.2021.00548)] [[CODE](https://github.com/Ghostish/BAT)] [**`pc.`**]
- Generative Adversarial Registration for Improved Conditional Deformable Templates. [[PUB](https://doi.org/10.1109/ICCV48922.2021.00390)] [**`medi.`**]
- GyroFlow: Gyroscope-Guided Unsupervised Optical Flow Learning. [[PUB](https://doi.org/10.1109/ICCV48922.2021.01263)] [[CODE](https://github.com/megvii-research/GyroFlow)]
- High-Resolution Optical Flow from 1D Attention and Correlation. [[PUB](https://doi.org/10.1109/ICCV48922.2021.01033)] [[CODE](https://github.com/haofeixu/flow1d)]
- HRegNet: A Hierarchical Network for Large-scale Outdoor LiDAR Point Cloud Registration. [[PUB](https://doi.org/10.1109/ICCV48922.2021.01571)] [[CODE](https://ispc-group.github.io/hregnet)] [**`pc.`**]
- LSG-CPD: Coherent Point Drift with Local Surface Geometry for Point Cloud Registration. [[PUB](https://doi.org/10.1109/ICCV48922.2021.01501)] [[CODE](https://github.com/ChirikjianLab/LSG-CPD)] [**`pc.`**]
- Matching in the Dark: A Dataset for Matching Image Pairs of Low-light Scenes. [[PUB](https://doi.org/10.1109/ICCV48922.2021.00597)]
- MosaicOS: A Simple and Effective Use of Object-Centric Images for Long-Tailed Object Detection. [[PUB](https://doi.org/10.1109/ICCV48922.2021.00047)] [[CODE](https://github.com/czhang0528/MosaicOS/)]
- OMNet: Learning Overlapping Mask for Partial-to-Partial Point Cloud Registration. [[PUB](https://doi.org/10.1109/ICCV48922.2021.00312)] [[CODE](https://github.com/megvii-research/OMNet)] [**`pc.`**]
- PCAM: Product of Cross-Attention Matrices for Rigid Registration of Point Clouds. [[PUB](https://doi.org/10.1109/ICCV48922.2021.01298)] [**`pc.`**]
- Provably Approximated Point Cloud Registration. [[PUB](https://doi.org/10.1109/ICCV48922.2021.01302)] [**`pc.`**]
- Sampling Network Guided Cross-Entropy Method for Unsupervised Point Cloud Registration. [[PUB](https://doi.org/10.1109/ICCV48922.2021.00607)] [[CODE](https://github.com/Jiang-HB/CEMNet)] [**`pc.`**]
- Sensor-Guided Optical Flow. [[PUB](https://doi.org/10.1109/ICCV48922.2021.00781)] [**`oth.`**]
- Separable Flow: Learning Motion Cost Volumes for Optical Flow Estimation. [[PUB](https://doi.org/10.1109/ICCV48922.2021.01063)] [**`oth.`**]
- Video Self-Stitching Graph Network for Temporal Action Localization. [[PUB](https://doi.org/10.1109/ICCV48922.2021.01340)] [[CODE](https://github.com/coolbay/VSGN)]

### NeurIPS
- Accurate Point Cloud Registration with Robust Optimal Transport. [[PUB](https://proceedings.neurips.cc/paper/2021/hash/2b0f658cbffd284984fb11d90254081f-Abstract.html)]
- CoFiNet: Reliable Coarse-to-fine Correspondences for Robust PointCloud Registration. [[PUB](https://proceedings.neurips.cc/paper/2021/hash/c85b2ea9a678e74fdc8bafe5d0707c31-Abstract.html)]
- Self-Supervised Learning of Event-Based Optical Flow with Spiking Neural Networks. [[PUB](https://proceedings.neurips.cc/paper/2021/hash/39d4b545fb02556829aab1db805021c3-Abstract.html)]
- Shape Registration in the Time of Transformers. [[PUB](https://proceedings.neurips.cc/paper/2021/hash/2d3d9d5373f378108cdbd30a3c52bd3e-Abstract.html)]
- Three-dimensional spike localization and improved motion correction for Neuropixels recordings. [[PUB](https://proceedings.neurips.cc/paper/2021/hash/b950ea26ca12daae142bd74dba4427c8-Abstract.html)] [[CODE](https://github.com/int-brain-lab/spikes_localization_registration.git)] [**`medi.`**]
- TransMatcher: Deep Image Matching Through Transformers for Generalizable Person Re-identification. [[PUB](https://proceedings.neurips.cc/paper/2021/hash/0f49c89d1e7298bb9930789c8ed59d48-Abstract.html)]

### ICLR
- Adversarial score matching and improved sampling for image generation. [[PUB](https://openreview.net/forum?id=eLfqMl3z3lq)] [**`dep.`**]

### AAAI
- An Unsupervised Sampling Approach for Image-Sentence Matching Using Document-level Structural Information. [[PUB](https://doi.org/10.1609/aaai.v35i15.17573)] [**`dep.`**]
- Computational Visual Ceramicology: Matching Image Outlines to Catalog Sketches. [[PUB](https://doi.org/10.1609/aaai.v35i17.17740)]
- Low-Rank Registration Based Manifolds for Convection-Dominated PDEs. [[PUB](https://doi.org/10.1609/aaai.v35i1.16116)] [**`dep.`**]
- Optical Flow Estimation from a Single Motion-blurred Image. [[PUB](https://doi.org/10.1609/aaai.v35i2.16172)]
- Similarity Reasoning and Filtration for Image-Text Matching. [[PUB](https://doi.org/10.1609/aaai.v35i2.16209)] [**`dep.`**]
- TAILOR: Teaching with Active and Incremental Learning for Object Registration. [[PUB](https://doi.org/10.1609/aaai.v35i18.18031)] [**`dep.`**]

### IJCAI
- GM-MLIC: Graph Matching based Multi-Label Image Classification. [[PUB](https://doi.org/10.24963/ijcai.2021/163)]
- Planning with Learned Dynamic Model for Unsupervised Point Cloud Registration. [[PUB](https://doi.org/10.24963/ijcai.2021/107)]
- RAFT: Recurrent All-Pairs Field Transforms for Optical Flow (Extended Abstract). [[PUB](https://doi.org/10.24963/ijcai.2021/662)]
- Step-Wise Hierarchical Alignment Network for Image-Text Matching. [[PUB](https://doi.org/10.24963/ijcai.2021/106)] [**`data.`**]

### TPAMI
- A Lightweight Optical Flow CNN - Revisiting Data Fidelity and Regularization. [[PUB](https://doi.org/10.1109/TPAMI.2020.2976928)] [[CODE](https://github.com/twhui/LiteFlowNet2)]
- Acceleration of Non-Rigid Point Set Registration With Downsampling and Gaussian Process Regression. [[PUB](https://doi.org/10.1109/TPAMI.2020.3043769)]
- DENAO: Monocular Depth Estimation Network With Auxiliary Optical Flow. [[PUB](https://doi.org/10.1109/TPAMI.2020.2977021)]
- Point Set Registration for 3D Range Scans Using Fuzzy Cluster-Based Metric and Efficient Global Optimization. [[PUB](https://doi.org/10.1109/TPAMI.2020.2978477)]
- Supervision by Registration and Triangulation for Landmark Detection. [[PUB](https://doi.org/10.1109/TPAMI.2020.2983935)]
- Topology-Aware Non-Rigid Point Cloud Registration. [[PUB](https://doi.org/10.1109/TPAMI.2019.2940655)]

### IJCV
- Deformable Image Registration Based on Functions of Bounded Generalized Deformation. [[PUB](https://doi.org/10.1007/s11263-021-01439-x)]
- Dual-view Snapshot Compressive Imaging via Optical Flow Aided Recurrent Neural Network. [[PUB](https://doi.org/10.1007/s11263-021-01532-1)] [[CODE](https://github.com/RuiyingLu/OFaNet-for-Dual-view-SCI)]
- Image Matching Across Wide Baselines: From Paper to Practice. [[PUB](https://doi.org/10.1007/s11263-020-01385-0)] [[CODE](https://github.com/ubc-vision/image-matching-benchmark)]
- Image Matching from Handcrafted to Deep Features: A Survey. [[PUB](https://doi.org/10.1007/s11263-020-01359-2)]

### TMI
- A Coarse-to-Fine Deformable Transformation Framework for Unsupervised Multi-Contrast MR Image Registration with Dual Consistency Constraint. [[PUB](https://doi.org/10.1109/TMI.2021.3059282)]
- Adaptive Weighting Landmark-Based Group-Wise Registration on Lung DCE-MRI Images. [[PUB](https://doi.org/10.1109/TMI.2020.3035292)] [**`medi.`**]
- Automatic Inter-Frame Patient Motion Correction for Dynamic Cardiac PET Using Deep Learning. [[PUB](https://doi.org/10.1109/TMI.2021.3082578)]
- GraphRegNet: Deep Graph Regularisation Networks on Sparse Keypoints for Dense Registration of 3D Lung CTs. [[PUB](https://doi.org/10.1109/TMI.2021.3073986)] [[CODE](https://github.com/multimodallearning/graphregnet)]
- LAPNet: Non-Rigid Registration Derived in k-Space for Magnetic Resonance Imaging. [[PUB](https://doi.org/10.1109/TMI.2021.3096131)]
- Map3D: Registration-Based Multi-Object Tracking on 3D Serial Whole Slide Images. [[PUB](https://doi.org/10.1109/TMI.2021.3069154)]
- MDPET: A Unified Motion Correction and Denoising Adversarial Network for Low-Dose Gated PET. [[PUB](https://doi.org/10.1109/TMI.2021.3076191)] [[CODE](https://github.com/bbbbbbzhou/MDPET)] [**`medi.`**]
- Pose-Dependent Weights and Domain Randomization for Fully Automatic X-Ray to CT Registration. [[PUB](https://doi.org/10.1109/TMI.2021.3073815)]
- Real-Time Nonrigid Mosaicking of Laparoscopy Images. [[PUB](https://doi.org/10.1109/TMI.2021.3065030)]
- Reconstruction of Orthographic Mosaics From Perspective X-Ray Images. [[PUB](https://doi.org/10.1109/TMI.2021.3093198)]
- Registration of Untracked 2D Laparoscopic Ultrasound to CT Images of the Liver Using Multi-Labelled Content-Based Image Retrieval. [[PUB](https://doi.org/10.1109/TMI.2020.3045348)] [**`medi.`**]
- S3Reg: Superfast Spherical Surface Registration Based on Deep Learning. [[PUB](https://doi.org/10.1109/TMI.2021.3069645)]
- Strain Energy Decay Predicts Elastic Registration Accuracy From Intraoperative Data Constraints. [[PUB](https://doi.org/10.1109/TMI.2021.3052523)]
- Uncertainty-Aware Annotation Protocol to Evaluate Deformable Registration Algorithms. [[PUB](https://doi.org/10.1109/TMI.2021.3070842)] [[CODE](https://github.com/LoicPeter/evaluation-deformable-registration)] [**`medi.`**]
- Weakly-Supervised Vessel Detection in Ultra-Widefield Fundus Photography via Iterative Multi-Modal Registration and Learning. [[PUB](https://doi.org/10.1109/TMI.2020.3027665)]

### MIA
- 3D Registration of pre-surgical prostate MRI and histopathology images via super-resolution volume reconstruction. [[PUB](https://doi.org/10.1016/j.media.2021.101957)] [**`medi.`**]
- A deep learning framework for pancreas segmentation with multi-atlas registration and 3D level-set. [[PUB](https://doi.org/10.1016/j.media.2020.101884)] [**`medi.`**]
- A hybrid, image-based and biomechanics-based registration approach to markerless intraoperative nodule localization during video-assisted thoracoscopic surgery. [[PUB](https://doi.org/10.1016/j.media.2021.101983)] [**`medi.`**]
- A novel approach to 2D/3D registration of X-ray images using Grangeat's relation. [[PUB](https://doi.org/10.1016/j.media.2020.101815)] [**`medi.`**]
- Anatomy-guided multimodal registration by learning segmentation without ground truth: Application to intraprocedural CBCT/MR liver segmentation and registration. [[PUB](https://doi.org/10.1016/j.media.2021.102041)] [**`medi.`**]
- Biomechanically constrained non-rigid MR-TRUS prostate registration using deep learning based 3D point cloud matching. [[PUB](https://doi.org/10.1016/j.media.2020.101845)] [**`medi.`**]
- CNN-based lung CT registration with multiple anatomical constraints. [[PUB](https://doi.org/10.1016/j.media.2021.102139)] [**`medi.`**]
- CycleMorph: Cycle consistent unsupervised deformable image registration. [[PUB](https://doi.org/10.1016/j.media.2021.102036)] [**`medi.`**]
- Deformation analysis of surface and bronchial structures in intraoperative pneumothorax using deformable mesh registration. [[PUB](https://doi.org/10.1016/j.media.2021.102181)] [**`medi.`**]
- Difficulty-aware hierarchical convolutional neural networks for deformable registration of brain MR images. [[PUB](https://doi.org/10.1016/j.media.2020.101817)] [**`medi.`**]
- End-to-end multimodal image registration via reinforcement learning. [[PUB](https://doi.org/10.1016/j.media.2020.101878)] [**`medi.`**]
- Fracture reduction planning and guidance in orthopaedic trauma surgery via multi-body image registration. [[PUB](https://doi.org/10.1016/j.media.2020.101917)] [**`medi.`**]
- Image registration: Maximum likelihood, minimum entropy and deep learning. [[PUB](https://doi.org/10.1016/j.media.2020.101939)] [**`medi.`**]
- Leveraging unsupervised image registration for discovery of landmark shape descriptor. [[PUB](https://doi.org/10.1016/j.media.2021.102157)] [**`medi.`**]
- Modeling dynamic radial contrast enhanced MRI with linear time invariant systems for motion correction in quantitative assessment of kidney function. [[PUB](https://doi.org/10.1016/j.media.2020.101880)] [**`medi.`**]
- OF-UMRN: Uncertainty-guided multitask regression network aided by optical flow for fully automated comprehensive analysis of carotid artery. [[PUB](https://doi.org/10.1016/j.media.2021.101982)]
- ProsRegNet: A deep learning framework for registration of MRI and histopathology images of the prostate. [[PUB](https://doi.org/10.1016/j.media.2020.101919)] [**`medi.`**]
- Re-Identification and growth detection of pulmonary nodules without image registration using 3D siamese neural networks. [[PUB](https://doi.org/10.1016/j.media.2020.101823)] [**`medi.`**]
- Real-time multimodal image registration with partial intraoperative point-set data. [[PUB](https://doi.org/10.1016/j.media.2021.102231)] [**`medi.`**]
- Rethinking medical image reconstruction via shape prior, going deeper and faster: Deep joint indirect registration and reconstruction. [[PUB](https://doi.org/10.1016/j.media.2020.101930)] [**`medi.`**]
- Shape registration with learned deformations for 3D shape reconstruction from sparse and incomplete point clouds. [[PUB](https://doi.org/10.1016/j.media.2021.102228)] [**`medi.`**]
- Towards improved breast mass detection using dual-view mammogram matching. [[PUB](https://doi.org/10.1016/j.media.2021.102083)] [**`medi.`**]
- Two-stage deep learning for accelerated 3D time-of-flight MRA without matched training data. [[PUB](https://doi.org/10.1016/j.media.2021.102047)] [**`dep.`**]
- Variational multi-task MRI reconstruction: Joint reconstruction, registration and super-resolution. [[PUB](https://doi.org/10.1016/j.media.2020.101941)] [**`medi.`**]
- Weakly-supervised learning of multi-modal features for regularised iterative descent in 3D image registration. [[PUB](https://doi.org/10.1016/j.media.2020.101822)] [**`medi.`**]

### MICCAI
- 4D-CBCT Registration with a FBCT-derived Plug-and-Play Feasibility Regularizer. [[PUB](https://doi.org/10.1007/978-3-030-87202-1_11)] [**`medi.`**]
- A Deep Discontinuity-Preserving Image Registration Network. [[PUB](https://doi.org/10.1007/978-3-030-87202-1_5)] [CODE](https://github.com/cistib/DDIR) [**`medi.`**]
- A Deep Network for Joint Registration and Parcellation of Cortical Surfaces. [[PUB](https://doi.org/10.1007/978-3-030-87202-1_17)] [CODE](https://github.com/zhaofenqiang/JointRegAndParc) [**`medi.`**]
- Conditional Deformable Image Registration with Convolutional Neural Network. [[PUB](https://doi.org/10.1007/978-3-030-87202-1_4)] [[CODE](https://github.com/cwmok/Conditional_LapIRN)] [**`medi.`**]
- Construction of Longitudinally Consistent 4D Infant Cerebellum Atlases Based on Deep Learning. [[PUB](https://doi.org/10.1007/978-3-030-87202-1_14)]
- Cross-modal Attention for MRI and Ultrasound Volume Registration. [[PUB](https://doi.org/10.1007/978-3-030-87202-1_7)] [[CODE](https://github.com/DIAL-RPI/Attention-Reg)] [**`medi.`**]
- Deep Iterative 2D/3D Registration. [[PUB](https://doi.org/10.1007/978-3-030-87202-1_37)]
- Determination of Error in 3D CT to 2D Fluoroscopy Image Registration for Endobronchial Guidance. [[PUB](https://doi.org/10.1007/978-3-030-87234-2_32)] [**`medi.`**]
- End-to-end Ultrasound Frame to Volume Registration. [[PUB](https://doi.org/10.1007/978-3-030-87202-1_6)] [[CODE](https://github.com/DIAL-RPI/FVR-Net)] [**`medi.`**]
- Federated Semi-supervised Medical Image Classification via Inter-client Relation Matching. [[PUB](https://doi.org/10.1007/978-3-030-87199-4_31)] [[CODE](https://github.com/liuquande/FedIRM)]
- GloFlow: Whole Slide Image Stitching from Video Using Optical Flow and Global Image Alignment. [[PUB](https://doi.org/10.1007/978-3-030-87237-3_50)]
- Joint Motion Correction and Super Resolution for Cardiac Segmentation via Latent Optimisation. [[PUB](https://doi.org/10.1007/978-3-030-87199-4_2)]
- Learning Dual Transformer Network for Diffeomorphic Registration. [[PUB](https://doi.org/10.1007/978-3-030-87202-1_13)]
- Learning Spatiotemporal Probabilistic Atlas of Fetal Brains with Anatomically Constrained Registration Network. [[PUB](https://doi.org/10.1007/978-3-030-87234-2_23)] [**`medi.`**]
- Learning Unsupervised Parameter-specific Affine Transformation for Medical Images Registration. [[PUB](https://doi.org/10.1007/978-3-030-87202-1_3)] [[CODE](https://github.com/xuuuuuuchen/PASTA)] [**`medi.`**]
- Medical Image Registration Based on Uncoupled Learning and Accumulative Enhancement. [[PUB](https://doi.org/10.1007/978-3-030-87202-1_1)] [**`medi.`**]
- Motion Correction for Liver DCE-MRI with Time-Intensity Curve Constraint. [[PUB](https://doi.org/10.1007/978-3-030-87234-2_69)] [**`medi.`**]
- Multi-scale Neural ODEs for 3D Medical Image Registration. [[PUB](https://doi.org/10.1007/978-3-030-87202-1_21)]
- Multi-view analysis of unregistered medical images using cross-view transformers. [[PUB](https://miccai2021.org/openaccess/paperlinks/2021/09/01/337-Paper1007.html)] [[CODE](https://github.com/gvtulder/cross-view-transformers)] [**`medi.`**]
- Nesterov Accelerated ADMM for Fast Diffeomorphic Image Registration. [[PUB](https://doi.org/10.1007/978-3-030-87202-1_15)]
- Revisiting iterative highly efficient optimisation schemes in medical image registration. [[PUB](https://doi.org/10.1007/978-3-030-87202-1_20)] [[CODE](https://github.com/multimodallearning/iter_lbp)] [**`medi.`**]
- SAME: Deformable Image Registration Based on Self-supervised Anatomical Embeddings. [[PUB](https://doi.org/10.1007/978-3-030-87202-1_9)]
- Segmentation, Classification, and Registration of Multi-modality Medical Imaging Data - MICCAI 2020 Challenges, ABCs 2020, L2R 2020, TN-SCUI 2020, Held in Conjunction with MICCAI 2020, Lima, Peru, October 4-8, 2020, Proceedings. [[PUB](https://doi.org/10.1007/978-3-030-71827-5)] [**`medi.`**]
- Unsupervised Diffeomorphic Surface Registration and Non-Linear Modelling. [[PUB](https://doi.org/10.1007/978-3-030-87202-1_12)] [[CODE](https://gitlab.kuleuven.be/u0132345/deepdiffeomorphicfaceregistration)] [**`medi.`**]
- Using Multiple Images and Contours for Deformable 3D-2D Registration of a Preoperative CT in Laparoscopic Liver Surgery. [[PUB](https://doi.org/10.1007/978-3-030-87202-1_63)] [**`medi.`**]
- Weakly Supervised Registration of Prostate MRI and Histopathology Images. [[PUB](https://doi.org/10.1007/978-3-030-87202-1_10)]

### IPMI
- Deep Learning Based Geometric Registration for Medical Images: How Accurate Can We Get Without Visual Features?. [[PUB](https://doi.org/10.1007/978-3-030-78191-0_2)] [[CODE](https://github.com/multimodallearning/deep-geo-reg)]
- Diffeomorphic Registration with Density Changes for the Analysis of Imbalanced Shapes. [[PUB](https://doi.org/10.1007/978-3-030-78191-0_3)] [**`medi.`**]
- HyperMorph: Amortized Hyperparameter Learning for Image Registration. [[PUB](https://doi.org/10.1007/978-3-030-78191-0_1)]
- Structural Connectome Atlas Construction in the Space of Riemannian Metrics. [[PUB](https://doi.org/10.1007/978-3-030-78191-0_23)] [**`medi.`**]

### JBHI
- 3D Image Segmentation With Sparse Annotation by Self-Training and Internal Registration. [[PUB](https://doi.org/10.1109/JBHI.2020.3038847)]
- Lung Respiratory Motion Estimation Based on Fast Kalman Filtering and 4D CT Image Registration. [[PUB](https://doi.org/10.1109/JBHI.2020.3030071)]
- Transfer Learning for Nonrigid 2D/3D Cardiovascular Images Registration. [[PUB](https://doi.org/10.1109/JBHI.2020.3045977)]

### MM
- A Stepwise Matching Method for Multi-modal Image based on Cascaded Network. [[PUB](https://doi.org/10.1145/3474085.3475644)]
- Conceptual and Syntactical Cross-modal Alignment with Cross-level Consistency for Image-Text Matching. [[PUB](https://doi.org/10.1145/3474085.3475380)] [**`data.`**]
- Research on Micro-Expression Spotting Method Based on Optical Flow Features. [[PUB](https://doi.org/10.1145/3474085.3479225)] [**`oth.`**]

### Robotics and Autonomous Systems
- A Benchmark for Point Clouds Registration Algorithms. [[PUB](https://www.sciencedirect.com/science/article/abs/pii/S0921889021000191?via%3Dihub)] [[CODE](https://github.com/iralabdisco/point_clouds_registration_benchmark?utm_source=catalyzex.com)] [**`pc.`**]

### JMLR
- Nonparametric Continuous Sensor Registration. [[PUB](https://jmlr.org/papers/v22/20-1468.html)]

### KDD
- Unveiling Fake Accounts at the Time of Registration: An Unsupervised Approach. [[PUB](https://doi.org/10.1145/3447548.3467094)]
- Weakly Supervised Spatial Deep Learning based on Imperfect Vector Labels with Registration Errors. [[PUB](https://doi.org/10.1145/3447548.3467301)]

### MOBICOM
- VI-eye: semantic-based 3D point cloud registration for infrastructure-assisted autonomous driving. [[PUB](https://doi.org/10.1145/3447993.3483276)] [**`pc.`**]

### NDSS
- From WHOIS to WHOWAS: A Large-Scale Measurement Study of Domain Registration Privacy under the GDPR. [[PUB](https://www.ndss-symposium.org/ndss-paper/from-whois-to-whowas-a-large-scale-measurement-study-of-domain-registration-privacy-under-the-gdpr/)] [**`data.`**]

## 2020

### CVPR
- 3DRegNet: A Deep Neural Network for 3D Point Registration. [[PUB](https://openaccess.thecvf.com/content_CVPR_2020/html/Pais_3DRegNet_A_Deep_Neural_Network_for_3D_Point_Registration_CVPR_2020_paper.html)]
- An Adaptive Neural Network for Unsupervised Mosaic Consistency Analysis in Image Forensics. [[PUB](https://openaccess.thecvf.com/content_CVPR_2020/html/Bammey_An_Adaptive_Neural_Network_for_Unsupervised_Mosaic_Consistency_Analysis_in_CVPR_2020_paper.html)]
- Deep Global Registration. [[PUB](https://arxiv.org/abs/2004.11540)] [**`pc.`**]
- DeepFLASH: An Efficient Network for Learning-Based Medical Image Registration. [[PUB](https://openaccess.thecvf.com/content_CVPR_2020/html/Wang_DeepFLASH_An_Efficient_Network_for_Learning-Based_Medical_Image_Registration_CVPR_2020_paper.html)]
- Efficient Dynamic Scene Deblurring Using Spatially Variant Deconvolution Network With Optical Flow Guided Training. [[PUB](https://openaccess.thecvf.com/content_CVPR_2020/html/Yuan_Efficient_Dynamic_Scene_Deblurring_Using_Spatially_Variant_Deconvolution_Network_With_CVPR_2020_paper.html)]
- Fast Symmetric Diffeomorphic Image Registration with Convolutional Neural Networks. [[PUB](https://openaccess.thecvf.com/content_CVPR_2020/html/Mok_Fast_Symmetric_Diffeomorphic_Image_Registration_with_Convolutional_Neural_Networks_CVPR_2020_paper.html)]
- Feature-metric Registration: A Fast Semi-supervised Approach for Robust Point Cloud Registration without Correspondences. [[PUB](https://arxiv.org/abs/2005.01014)] [[CODE](https://github.com/XiaoshuiHuang/fmr)] [**`pc.`**]
- Flow2Stereo: Effective Self-Supervised Learning of Optical Flow and Stereo Matching. [[PUB](https://openaccess.thecvf.com/content_CVPR_2020/html/Liu_Flow2Stereo_Effective_Self-Supervised_Learning_of_Optical_Flow_and_Stereo_Matching_CVPR_2020_paper.html)]
- Global Optimality for Point Set Registration Using Semidefinite Programming. [[PUB](https://openaccess.thecvf.com/content_CVPR_2020/html/Iglesias_Global_Optimality_for_Point_Set_Registration_Using_Semidefinite_Programming_CVPR_2020_paper.html)]
- Graph Structured Network for Image-Text Matching. [[PUB](https://openaccess.thecvf.com/content_CVPR_2020/html/Liu_Graph_Structured_Network_for_Image-Text_Matching_CVPR_2020_paper.html)] [[CODE](https://github.com/CrossmodalGroup/GSMN)] [**`data.`**]
- Gum-Net: Unsupervised Geometric Matching for Fast and Accurate 3D Subtomogram Image Alignment and Averaging. [[PUB](https://openaccess.thecvf.com/content_CVPR_2020/html/Zeng_Gum-Net_Unsupervised_Geometric_Matching_for_Fast_and_Accurate_3D_Subtomogram_CVPR_2020_paper.html)]
- IMRAM: Iterative Matching With Recurrent Attention Memory for Cross-Modal Image-Text Retrieval. [[PUB](https://openaccess.thecvf.com/content_CVPR_2020/html/Chen_IMRAM_Iterative_Matching_With_Recurrent_Attention_Memory_for_Cross-Modal_Image-Text_CVPR_2020_paper.html)]
- Learning by Analogy: Reliable Supervision From Transformations for Unsupervised Optical Flow Estimation. [[PUB](https://openaccess.thecvf.com/content_CVPR_2020/html/Liu_Learning_by_Analogy_Reliable_Supervision_From_Transformations_for_Unsupervised_Optical_CVPR_2020_paper.html)]
- Learning multiview 3D point cloud registration. [[PUB](https://arxiv.org/abs/2001.05119)] [[CODE](https://github.com/zgojcic/3D_multiview_reg)] [**`pc.`**] :fire:
- Learning Video Stabilization Using Optical Flow. [[PUB](https://openaccess.thecvf.com/content_CVPR_2020/html/Yu_Learning_Video_Stabilization_Using_Optical_Flow_CVPR_2020_paper.html)]
- More Grounded Image Captioning by Distilling Image-Text Matching Model. [[PUB](https://openaccess.thecvf.com/content_CVPR_2020/html/Zhou_More_Grounded_Image_Captioning_by_Distilling_Image-Text_Matching_Model_CVPR_2020_paper.html)] [**`data.`**]
- Multi-Modality Cross Attention Network for Image and Sentence Matching. [[PUB](https://openaccess.thecvf.com/content_CVPR_2020/html/Wei_Multi-Modality_Cross_Attention_Network_for_Image_and_Sentence_Matching_CVPR_2020_paper.html)] [**`dep.`**]
- Optical Flow in Dense Foggy Scenes Using Semi-Supervised Learning. [[PUB](https://openaccess.thecvf.com/content_CVPR_2020/html/Yan_Optical_Flow_in_Dense_Foggy_Scenes_Using_Semi-Supervised_Learning_CVPR_2020_paper.html)]
- Quasi-Newton Solver for Robust Non-Rigid Registration. [[PUB](https://openaccess.thecvf.com/content_CVPR_2020/html/Yao_Quasi-Newton_Solver_for_Robust_Non-Rigid_Registration_CVPR_2020_paper.html)]
- SampleNet: Differentiable Point Cloud Sampling. [[PUB](http://openaccess.thecvf.com/content_CVPR_2020/papers/Lang_SampleNet_Differentiable_Point_Cloud_Sampling_CVPR_2020_paper.pdf)] [[CODE](https://github.com/itailang/SampleNet)] [**`pc.`**] :fire:
- Scene Recomposition by Learning-Based ICP. [[PUB](https://openaccess.thecvf.com/content_CVPR_2020/html/Izadinia_Scene_Recomposition_by_Learning-Based_ICP_CVPR_2020_paper.html)]
- ScopeFlow: Dynamic Scene Scoping for Optical Flow. [[PUB](https://openaccess.thecvf.com/content_CVPR_2020/html/Bar-Haim_ScopeFlow_Dynamic_Scene_Scoping_for_Optical_Flow_CVPR_2020_paper.html)]
- Single Image Optical Flow Estimation With an Event Camera. [[PUB](https://openaccess.thecvf.com/content_CVPR_2020/html/Pan_Single_Image_Optical_Flow_Estimation_With_an_Event_Camera_CVPR_2020_paper.html)] [**`oth.`**]
- Smooth Shells: Multi-Scale Shape Registration With Functional Maps. [[PUB](https://openaccess.thecvf.com/content_CVPR_2020/html/Eisenberger_Smooth_Shells_Multi-Scale_Shape_Registration_With_Functional_Maps_CVPR_2020_paper.html)]
- Unsupervised Multi-Modal Image Registration via Geometry Preserving Image-to-Image Translation. [[PUB](https://openaccess.thecvf.com/content_CVPR_2020/html/Arar_Unsupervised_Multi-Modal_Image_Registration_via_Geometry_Preserving_Image-to-Image_Translation_CVPR_2020_paper.html)]
- Upgrading Optical Flow to 3D Scene Flow Through Optical Expansion. [[PUB](https://openaccess.thecvf.com/content_CVPR_2020/html/Yang_Upgrading_Optical_Flow_to_3D_Scene_Flow_Through_Optical_Expansion_CVPR_2020_paper.html)]
- VOLDOR: Visual Odometry From Log-Logistic Dense Optical Flow Residuals. [[PUB](https://openaccess.thecvf.com/content_CVPR_2020/html/Min_VOLDOR_Visual_Odometry_From_Log-Logistic_Dense_Optical_Flow_Residuals_CVPR_2020_paper.html)]
- Warping Residual Based Image Stitching for Large Parallax. [[PUB](https://openaccess.thecvf.com/content_CVPR_2020/html/Lee_Warping_Residual_Based_Image_Stitching_for_Large_Parallax_CVPR_2020_paper.html)] [**`oth.`**]

### ECCV
- A Closest Point Proposal for MCMC-based Probabilistic Surface Registration. [[PUB](https://doi.org/10.1007/978-3-030-58520-4_17)]
- Adaptive Offline Quintuplet Loss for Image-Text Matching. [[PUB](https://doi.org/10.1007/978-3-030-58601-0_33)] [**`data.`**]
- Consensus-Aware Visual-Semantic Embedding for Image-Text Matching. [[PUB](https://doi.org/10.1007/978-3-030-58586-0_2)]
- Deep Complementary Joint Model for Complex Scene Registration and Few-Shot Segmentation on Medical Images. [[PUB](https://doi.org/10.1007/978-3-030-58523-5_45)]
- DeepGMR: Learning Latent Gaussian Mixture Models for Registration. [[PUB](https://doi.org/10.1007/978-3-030-58558-7_43)]
- Image Stitching and Rectification for Hand-Held Cameras. [[PUB](https://doi.org/10.1007/978-3-030-58571-6_15)] [**`oth.`**]
- Improving Optical Flow on a Pyramid Level. [[PUB](https://doi.org/10.1007/978-3-030-58604-1_46)] [**`oth.`**]
- Iterative Distance-Aware Similarity Matrix Convolution with Mutual-Supervised Point Elimination for Efficient Point Cloud Registration. [[PUB](https://doi.org/10.1007/978-3-030-58586-0_23)] [[CODE](https://github.com/jiahaowork/idam)]
- Joint 3D Layout and Depth Prediction from a Single Indoor Panorama Image. [[PUB](https://doi.org/10.1007/978-3-030-58517-4_39)] [**`oth.`**]
- JSSR: A Joint Synthesis, Segmentation, and Registration System for 3D Multi-modal Image Alignment of Large-Scale Pathological CT Scans. [[PUB](https://doi.org/10.1007/978-3-030-58601-0_16)]
- LiteFlowNet3: Resolving Correspondence Ambiguity for More Accurate Optical Flow Estimation. [[PUB](https://doi.org/10.1007/978-3-030-58565-5_11)]
- Optical Flow Distillation: Towards Efficient and Stable Video Style Transfer. [[PUB](https://doi.org/10.1007/978-3-030-58539-6_37)] [**`oth.`**]
- Polarized Optical-Flow Gyroscope. [[PUB](https://doi.org/10.1007/978-3-030-58517-4_22)] [**`oth.`**]
- RAFT: Recurrent All-Pairs Field Transforms for Optical Flow. [[PUB](https://doi.org/10.1007/978-3-030-58536-5_24)]
- S2DNet: Learning Image Features for Accurate Sparse-to-Dense Matching. [[PUB](https://doi.org/10.1007/978-3-030-58580-8_37)]
- Single-Image Depth Prediction Makes Feature Matching Easier. [[PUB](https://doi.org/10.1007/978-3-030-58517-4_28)]
- Spike-FlowNet: Event-Based Optical Flow Estimation with Energy-Efficient Hybrid Neural Networks. [[PUB](https://doi.org/10.1007/978-3-030-58526-6_22)]
- Unsupervised Learning of Optical Flow with Deep Feature Similarity. [[PUB](https://doi.org/10.1007/978-3-030-58586-0_11)]
- What Matters in Unsupervised Optical Flow. [[PUB](https://doi.org/10.1007/978-3-030-58536-5_33)]
- Why Do These Match? Explaining the Behavior of Image Similarity Models. [[PUB](https://doi.org/10.1007/978-3-030-58621-8_38)] [**`dep.`**]

### NeurIPS
- CoMIR: Contrastive Multimodal Image Representation for Registration. [[PUB](https://proceedings.neurips.cc/paper/2020/hash/d6428eecbe0f7dff83fc607c5044b2b9-Abstract.html)]
- Displacement-Invariant Matching Cost Learning for Accurate Optical Flow Estimation. [[PUB](https://proceedings.neurips.cc/paper/2020/hash/add5aebfcb33a2206b6497d53bc4f309-Abstract.html)] [**`oth.`**]
- LoopReg: Self-supervised Learning of Implicit Surface Correspondences, Pose and Shape for 3D Human Mesh Registration. [[PUB](https://proceedings.neurips.cc/paper/2020/hash/970af30e481057c48f87e101b61e6994-Abstract.html)]
- MosAIc: Finding Artistic Connections across Culture with Conditional Image Retrieval. [[PUB](http://proceedings.mlr.press/v133/hamilton21a.html)]

### ICLR
- Deformable Kernels: Adapting Effective Receptive Fields for Object Deformation. [[PUB](https://openreview.net/forum?id=SkxSv6VFvS)]

### AAAI
- Every Frame Counts: Joint Learning of Video Segmentation and Optical Flow. [[PUB](https://doi.org/10.1609/aaai.v34i07.6699)]
- Expressing Objects Just Like Words: Recurrent Visual Embedding for Image-Text Matching. [[PUB](https://doi.org/10.1609/aaai.v34i07.6631)]
- HAL: Improved Text-Image Matching by Mitigating Visual Semantic Hubs. [[PUB](https://doi.org/10.1609/aaai.v34i07.6823)] [**`oth.`**]
- OF-MSRN: Optical Flow-Auxiliary Multi-Task Regression Network for Direct Quantitative Measurement, Segmentation and Motion Estimation. [[PUB](https://doi.org/10.1609/aaai.v34i01.5475)]
- Optical Flow in Deep Visual Tracking. [[PUB](https://doi.org/10.1609/aaai.v34i07.6890)]

### IJCAI
- Bi-level Probabilistic Feature Learning for Deformable Image Registration. [[PUB](https://doi.org/10.24963/ijcai.2020/101)]

### TPAMI
- Aggregated Wasserstein Distance and State Registration for Hidden Markov Models. [[PUB](https://doi.org/10.1109/TPAMI.2019.2908635)]
- Distance Surface for Event-Based Optical Flow. [[PUB](https://doi.org/10.1109/TPAMI.2020.2986748)] [**`oth.`**]
- Image and Sentence Matching via Semantic Concepts and Order Learning. [[PUB](https://doi.org/10.1109/TPAMI.2018.2883466)]
- Models Matter, So Does Training: An Empirical Study of CNNs for Optical Flow Estimation. [[PUB](https://doi.org/10.1109/TPAMI.2019.2894353)] [[CODE](https://github.com/NVlabs/PWC-Net)]
- Unsupervised Learning of a Hierarchical Spiking Neural Network for Optical Flow Estimation: From Events to Global Motion Perception. [[PUB](https://doi.org/10.1109/TPAMI.2019.2903179)] [[CODE](https://github.com/tudelft/cuSNN)]

### IJCV
- Learning Multi-human Optical Flow. [[PUB](https://doi.org/10.1007/s11263-019-01279-w)]
- Mix and Match Networks: Cross-Modal Alignment for Zero-Pair Image-to-Image Translation. [[PUB](https://doi.org/10.1007/s11263-020-01340-z)] [**`data.`**]

### TMI
- ANHIR: Automatic Non-Rigid Histological Image Registration Challenge. [[PUB](https://doi.org/10.1109/TMI.2020.2986331)]
- Automatic Registration Between Dental Cone-Beam CT and Scanned Surface via Deep Pose Regression Neural Networks and Clustered Similarities. [[PUB](https://doi.org/10.1109/TMI.2020.3007520)]
- Breast Cancer: Model Reconstruction and Image Registration From Segmented Deformed Image Using Visual and Force Based Analysis. [[PUB](https://doi.org/10.1109/TMI.2019.2946629)]
- Deep Learning-Based Detection and Correction of Cardiac MR Motion Artefacts During Reconstruction for High-Quality Segmentation. [[PUB](https://doi.org/10.1109/TMI.2020.3008930)]
- Deformable Slice-to-Volume Registration for Motion Correction of Fetal Body and Placenta MRI. [[PUB](https://doi.org/10.1109/TMI.2020.2974844)]
- Evaluation of MRI to Ultrasound Registration Methods for Brain Shift Correction: The CuRIOUS2018 Challenge. [[PUB](https://doi.org/10.1109/TMI.2019.2935060)]
- Head Motion Correction Based on Filtered Backprojection in Helical CT Scanning. [[PUB](https://doi.org/10.1109/TMI.2019.2953974)] [**`medi.`**]
- Learning an Attention Model for Robust 2-D/3-D Registration Using Point-To-Plane Correspondences. [[PUB](https://doi.org/10.1109/TMI.2020.2988410)]
- Lung 4D CT Image Registration Based on High-Order Markov Random Field. [[PUB](https://doi.org/10.1109/TMI.2019.2937458)]
- Motion Dependent and Spatially Variant Resolution Modeling for PET Rigid Motion Correction. [[PUB](https://doi.org/10.1109/TMI.2019.2962237)]
- One-Shot Learning for Deformable Medical Image Registration and Periodic Motion Tracking. [[PUB](https://doi.org/10.1109/TMI.2020.2972616)]
- Progressively Trained Convolutional Neural Networks for Deformable Image Registration. [[PUB](https://doi.org/10.1109/TMI.2019.2953788)]
- PSIGAN: Joint Probabilistic Segmentation and Image Distribution Matching for Unpaired Cross-Modality Adaptation-Based MRI Segmentation. [[PUB](https://doi.org/10.1109/TMI.2020.3011626)]
- Robust Multi-View 2-D/3-D Registration Using Point-To-Plane Correspondence Model. [[PUB](https://doi.org/10.1109/TMI.2019.2922931)] [**`medi.`**]
- Simultaneous Morphological and Flow Imaging Enabled by Megahertz Intravascular Doppler Optical Coherence Tomography. [[PUB](https://doi.org/10.1109/TMI.2019.2948258)]
- Software-Based Phase Control, Video-Rate Imaging, and Real-Time Mosaicing With a Lissajous-Scanned Confocal Microscope. [[PUB](https://doi.org/10.1109/TMI.2019.2942552)] [**`medi.`**]

### MIA
- Groupwise registration with global-local graph shrinkage in atlas construction. [[PUB](https://doi.org/10.1016/j.media.2020.101711)] [**`medi.`**]
- Hubless keypoint-based 3D deformable groupwise registration. [[PUB](https://doi.org/10.1016/j.media.2019.101564)] [**`medi.`**]
- Multi-atlas image registration of clinical data with automated quality assessment using ventricle segmentation. [[PUB](https://doi.org/10.1016/j.media.2020.101698)] [**`medi.`**]
- SLIR: Synthesis, localization, inpainting, and registration for image-guided thermal ablation of liver tumors. [[PUB](https://doi.org/10.1016/j.media.2020.101763)] [**`medi.`**]

### MICCAI
- 2D X-Ray Mammogram and 3D Breast MRI Registration. [[PUB](https://doi.org/10.1007/978-3-030-59725-2_15)] [**`medi.`**]
- Adversarial Uni- and Multi-modal Stream Networks for Multimodal Image Registration. [[PUB](https://doi.org/10.1007/978-3-030-59716-0_22)]
- Anatomical Data Augmentation via Fluid-Based Image Registration. [[PUB](https://doi.org/10.1007/978-3-030-59716-0_31)] [[CODE](https://github.com/uncbiag/easyreg)] [**`medi.`**]
- Are Registration Uncertainty and Error Monotonically Associated?. [[PUB](https://doi.org/10.1007/978-3-030-59716-0_26)] [**`medi.`**]
- Clinically Translatable Direct Patlak Reconstruction from Dynamic PET with Motion Correction Using Convolutional Neural Network. [[PUB](https://doi.org/10.1007/978-3-030-59728-3_77)]
- Database Annotation with Few Examples: An Atlas-Based Framework Using Diffeomorphic Registration of 3D Trees. [[PUB](https://doi.org/10.1007/978-3-030-59716-0_16)]
- Deep Learning Based Registration Using Spatial Gradients and Noisy Segmentation Labels. [[PUB](https://doi.org/10.1007/978-3-030-71827-5_11)] [[CODE](https://github.com/TheoEst/abdominal_registration)]
- Deformation Aware Augmented Reality for Craniotomy Using 3D/2D Non-rigid Registration of Cortical Vessels. [[PUB](https://doi.org/10.1007/978-3-030-59719-1_71)] [**`medi.`**]
- Discrete Unsupervised 3D Registration Methods for the Learn2Reg Challenge. [[PUB](https://doi.org/10.1007/978-3-030-71827-5_8)]
- Flexible Bayesian Modelling for Nonlinear Image Registration. [[PUB](https://doi.org/10.1007/978-3-030-59716-0_25)]
- Fluid Registration Between Lung CT and Stationary Chest Tomosynthesis Images. [[PUB](https://doi.org/10.1007/978-3-030-59716-0_30)]
- Generalizing Spatial Transformers to Projective Geometry with Applications to 2D/3D Registration. [[PUB](https://doi.org/10.1007/978-3-030-59716-0_32)] [[CODE](https://github.com/gaocong13/Projective-Spatial-Transformers)] [**`medi.`**]
- Highly Accurate and Memory Efficient Unsupervised Learning-Based Discrete CT Registration Using 2.5D Displacement Search. [[PUB](https://doi.org/10.1007/978-3-030-59716-0_19)] [[CODE](https://github.com/multimodallearning/pdd2.5/)] [**`medi.`**]
- Interpretation of Disease Evidence for Medical Images Using Adversarial Deformation Fields. [[PUB](https://doi.org/10.1007/978-3-030-59713-9_71)]
- Large Deformation Diffeomorphic Image Registration with Laplacian Pyramid Networks. [[PUB](https://doi.org/10.1007/978-3-030-59716-0_21)]
- Large Deformation Image Registration with Anatomy-Aware Laplacian Pyramid Networks. [[PUB](https://doi.org/10.1007/978-3-030-71827-5_7)]
- Learning a Deformable Registration Pyramid. [[PUB](https://doi.org/10.1007/978-3-030-71827-5_10)] [[CODE](https://github.com/ngunnar/learning-a-deformable-registration-pyramid)]
- Local Contractive Registration for Quantification of Tissue Shrinkage in Assessment of Microwave Ablation. [[PUB](https://doi.org/10.1007/978-3-030-59716-0_13)] [**`medi.`**]
- Longitudinal Image Registration with Temporal-Order and Subject-Specificity Discrimination. [[PUB](https://doi.org/10.1007/978-3-030-59716-0_24)]
- MR-to-US Registration Using Multiclass Segmentation of Hepatic Vasculature with a Reduced 3D U-Net. [[PUB](https://doi.org/10.1007/978-3-030-59716-0_27)]
- Multi-step, Learning-Based, Semi-supervised Image Registration Algorithm. [[PUB](https://doi.org/10.1007/978-3-030-71827-5_12)]
- MvMM-RegNet: A New Image Registration Framework Based on Multivariate Mixture Model and Neural Network Estimation. [[PUB](https://doi.org/10.1007/978-3-030-59716-0_15)] [[CODE](https://zmiclab.github.io/projects.html)] [**`medi.`**]
- Non-Rigid Volume to Surface Registration Using a Data-Driven Biomechanical Model. [[PUB](https://doi.org/10.1007/978-3-030-59719-1_70)] [[CODE](https://gitlab.com/nct_tso_public/Volume2SurfaceCNN)] [**`medi.`**]
- Pair-Wise and Group-Wise Deformation Consistency in Deep Registration Network. [[PUB](https://doi.org/10.1007/978-3-030-59716-0_17)] [**`medi.`**]
- Semantic Hierarchy Guided Registration Networks for Intra-subject Pulmonary CT Image Alignment. [[PUB](https://doi.org/10.1007/978-3-030-59716-0_18)] [**`medi.`**]
- Semi-supervised Training of Optical Flow Convolutional Neural Networks in Ultrasound Elastography. [[PUB](https://doi.org/10.1007/978-3-030-59716-0_48)]
- Unsupervised Learning Model for Registration of Multi-phase Ultra-Widefield Fluorescein Angiography. [[PUB](https://doi.org/10.1007/978-3-030-59716-0_20)]

### JBHI
- REMPE: Registration of Retinal Images Through Eye Modelling and Pose Estimation. [[PUB](https://doi.org/10.1109/JBHI.2020.2984483)]
- Unsupervised 3D End-to-End Medical Image Registration With Volume Tweening Network. [[PUB](https://doi.org/10.1109/JBHI.2019.2951024)]

### MM
- A Smart-Site-Survey System using Image-based 3D Metric Reconstruction and Interactive Panorama Visualization. [[PUB](https://doi.org/10.1145/3394171.3414425)]
- Context-Aware Multi-View Summarization Network for Image-Text Matching. [[PUB](https://doi.org/10.1145/3394171.3413961)]
- Emotion-Based End-to-End Matching Between Image and Music in Valence-Arousal Space. [[PUB](https://doi.org/10.1145/3394171.3413776)]

### 3DV
- Registration Loss Learning for Deep Probabilistic Point Set Registration. [[PUB](https://arxiv.org/abs/2011.02229)] [[code-pytorch](https://github.com/felja633/RLLReg)] [**`pc.`**]

### EMNLP
- NLP Service APIs and Models for Efficient Registration of New Clients. [[PUB](https://doi.org/10.18653/v1/2020.findings-emnlp.357)]

### SIGIR
- FashionBERT: Text and Image Matching with Adaptive Loss for Cross-modal Retrieval. [[PUB](https://doi.org/10.1145/3397271.3401430)]

## 2019

### CVPR
- 3D Local Features for Direct Pairwise Registration. [[PUB](http://openaccess.thecvf.com/content_CVPR_2019/papers/Deng_3D_Local_Features_for_Direct_Pairwise_Registration_CVPR_2019_paper.pdf)] [**`pc.`**]
- Bridging Stereo Matching and Optical Flow via Spatiotemporal Correspondence. [[PUB](http://openaccess.thecvf.com/content_CVPR_2019/html/Lai_Bridging_Stereo_Matching_and_Optical_Flow_via_Spatiotemporal_Correspondence_CVPR_2019_paper.html)]
- Competitive Collaboration: Joint Unsupervised Learning of Depth, Camera Motion, Optical Flow and Motion Segmentation. [[PUB](http://openaccess.thecvf.com/content_CVPR_2019/html/Ranjan_Competitive_Collaboration_Joint_Unsupervised_Learning_of_Depth_Camera_Motion_Optical_CVPR_2019_paper.html)]
- DeepMapping: Unsupervised Map Estimation From Multiple Point Clouds. [[PUB](https://arxiv.org/abs/1811.11397)] [[CODE](https://ai4ce.github.io/DeepMapping/)] [**`pc.`**] :fire:
- FilterReg: Robust and Efficient Probabilistic Point-Set Registration using Gaussian Filter and Twist Parameterization. [[PUB](https://arxiv.org/abs/1811.10136)] [[CODE](https://bitbucket.org/gaowei19951004/poser/src/master/)] [**`pc.`**]
- Hierarchical Deep Stereo Matching on High-Resolution Images. [[PUB](http://openaccess.thecvf.com/content_CVPR_2019/html/Yang_Hierarchical_Deep_Stereo_Matching_on_High-Resolution_Images_CVPR_2019_paper.html)]
- Iterative Residual Refinement for Joint Optical Flow and Occlusion Estimation. [[PUB](http://openaccess.thecvf.com/content_CVPR_2019/html/Hur_Iterative_Residual_Refinement_for_Joint_Optical_Flow_and_Occlusion_Estimation_CVPR_2019_paper.html)]
- Learning Structure-And-Motion-Aware Rolling Shutter Correction. [[PUB](http://openaccess.thecvf.com/content_CVPR_2019/html/Zhuang_Learning_Structure-And-Motion-Aware_Rolling_Shutter_Correction_CVPR_2019_paper.html)]
- Metric Learning for Image Registration. [[PUB](http://openaccess.thecvf.com/content_CVPR_2019/html/Niethammer_Metric_Learning_for_Image_Registration_CVPR_2019_paper.html)]
- Multiview 2D/3D Rigid Registration via a Point-Of-Interest Network for Tracking and Triangulation. [[PUB](http://openaccess.thecvf.com/content_CVPR_2019/html/Liao_Multiview_2D3D_Rigid_Registration_via_a_Point-Of-Interest_Network_for_Tracking_CVPR_2019_paper.html)]
- Networks for Joint Affine and Non-Parametric Image Registration. [[PUB](http://openaccess.thecvf.com/content_CVPR_2019/html/Shen_Networks_for_Joint_Affine_and_Non-Parametric_Image_Registration_CVPR_2019_paper.html)]
- PointNetLK: Point Cloud Registration using PointNet. [[PUB](https://arxiv.org/abs/1903.05711)] [[code-pytorch](https://github.com/hmgoforth/PointNetLK)] [**`pc.`**] :fire:
- PointNetLK: Robust & Efficient Point Cloud Registration using PointNet. [[PUB](https://arxiv.org/abs/1903.05711)] [[code-pytorch](https://github.com/hmgoforth/PointNetLK)] [**`pc.`**] :fire:
- PointNetLK: Robust &amp; Efficient Point Cloud Registration Using PointNet. [[PUB](http://openaccess.thecvf.com/content_CVPR_2019/html/Aoki_PointNetLK_Robust__Efficient_Point_Cloud_Registration_Using_PointNet_CVPR_2019_paper.html)] [[CODE](https://github.com/hmgoforth/PointNetLK)]
- Privacy Protection in Street-View Panoramas Using Depth and Multi-View Imagery. [[PUB](http://openaccess.thecvf.com/content_CVPR_2019/html/Uittenbogaard_Privacy_Protection_in_Street-View_Panoramas_Using_Depth_and_Multi-View_Imagery_CVPR_2019_paper.html)] [**`data.`**]
- RF-Net: An End-To-End Image Matching Network Based on Receptive Field. [[PUB](http://openaccess.thecvf.com/content_CVPR_2019/html/Shen_RF-Net_An_End-To-End_Image_Matching_Network_Based_on_Receptive_Field_CVPR_2019_paper.html)]
- SDRSAC: Semidefinite-Based Randomized Approach for Robust Point Cloud Registration without Correspondences. [[PUB](https://arxiv.org/abs/1904.03483)] [[matlab](https://github.com/intellhave/SDRSAC)] [**`pc.`**]
- SelFlow: Self-Supervised Learning of Optical Flow. [[PUB](http://openaccess.thecvf.com/content_CVPR_2019/html/Liu_SelFlow_Self-Supervised_Learning_of_Optical_Flow_CVPR_2019_paper.html)]
- UnOS: Unified Unsupervised Optical-Flow and Stereo-Depth Estimation by Watching Videos. [[PUB](http://openaccess.thecvf.com/content_CVPR_2019/html/Wang_UnOS_Unified_Unsupervised_Optical-Flow_and_Stereo-Depth_Estimation_by_Watching_Videos_CVPR_2019_paper.html)]
- Unsupervised Event-Based Learning of Optical Flow, Depth, and Egomotion. [[PUB](http://openaccess.thecvf.com/content_CVPR_2019/html/Zhu_Unsupervised_Event-Based_Learning_of_Optical_Flow_Depth_and_Egomotion_CVPR_2019_paper.html)]
- Unsupervised Image Matching and Object Discovery as Optimization. [[PUB](http://openaccess.thecvf.com/content_CVPR_2019/html/Vo_Unsupervised_Image_Matching_and_Object_Discovery_as_Optimization_CVPR_2019_paper.html)]

### ICCV
- A Deep Step Pattern Representation for Multimodal Retinal Image Registration. [[PUB](https://doi.org/10.1109/ICCV.2019.00518)]
- Accelerated Gravitational Point Set Alignment with Altered Physical Laws. [[PUB](http://openaccess.thecvf.com/content_ICCV_2019/papers/Golyanik_Accelerated_Gravitational_Point_Set_Alignment_With_Altered_Physical_Laws_ICCV_2019_paper.pdf)] [**`pc.`**]
- ACMM: Aligned Cross-Modal Memory for Few-Shot Image and Sentence Matching. [[PUB](https://doi.org/10.1109/ICCV.2019.00587)] [**`data.`**]
- Adversarial Representation Learning for Text-to-Image Matching. [[PUB](https://doi.org/10.1109/ICCV.2019.00591)]
- AFD-Net: Aggregated Feature Difference Learning for Cross-Spectral Image Patch Matching. [[PUB](https://doi.org/10.1109/ICCV.2019.00311)]
- Attacking Optical Flow. [[PUB](https://doi.org/10.1109/ICCV.2019.00249)]
- Automatic and Robust Skull Registration Based on Discrete Uniformization. [[PUB](https://doi.org/10.1109/ICCV.2019.00052)] [**`medi.`**]
- Better and Faster: Exponential Loss for Image Patch Matching. [[PUB](https://doi.org/10.1109/ICCV.2019.00491)]
- Bridging the Domain Gap for Ground-to-Aerial Image Matching. [[PUB](https://doi.org/10.1109/ICCV.2019.00056)]
- Deep Closest Point: Learning Representations for Point Cloud Registration. [[PUB](https://doi.org/10.1109/ICCV.2019.00362)] [**`pc.`**]
- DeepVCP: An End-to-End Deep Neural Network for 3D Point Cloud Registration. [[PUB](https://arxiv.org/abs/1905.04153v2)] [**`pc.`**]
- DeepVCP: An End-to-End Deep Neural Network for Point Cloud Registration. [[PUB](https://doi.org/10.1109/ICCV.2019.00010)]
- Efficient and Robust Registration on the 3D Special Euclidean Group. [[PUB](https://doi.org/10.1109/ICCV.2019.00598)] [**`pc.`**]
- Efficient Learning on Point Clouds with Basis Point Sets. [[PUB](http://openaccess.thecvf.com/content_ICCV_2019/papers/Prokudin_Efficient_Learning_on_Point_Clouds_With_Basis_Point_Sets_ICCV_2019_paper.pdf)] [[CODE](https://github.com/sergeyprokudin/bps)] [**`pc.`**] :fire:
- Hallucinating IDT Descriptors and I3D Optical Flow Features for Action Recognition With CNNs. [[PUB](https://doi.org/10.1109/ICCV.2019.00879)]
- Linearly Converging Quasi Branch and Bound Algorithms for Global Rigid Registration. [[PUB](https://doi.org/10.1109/ICCV.2019.00171)]
- RainFlow: Optical Flow Under Rain Streaks and Rain Veiling Effect. [[PUB](https://doi.org/10.1109/ICCV.2019.00740)]
- Recursive Cascaded Networks for Unsupervised Medical Image Registration. [[PUB](https://doi.org/10.1109/ICCV.2019.01070)] [[CODE](https://github.com/zsyzzsoft/Recursive-Cascaded-Networks)]
- Robust Variational Bayesian Point Set Registration. [[PUB](https://doi.org/10.1109/ICCV.2019.01000)] [**`pc.`**]
- Saliency-Guided Attention Network for Image-Sentence Matching. [[PUB](https://doi.org/10.1109/ICCV.2019.00585)] [**`data.`**]
- Visual Semantic Reasoning for Image-Text Matching. [[PUB](https://doi.org/10.1109/ICCV.2019.00475)] [**`data.`**]

### NeurIPS
- Arbicon-Net: Arbitrary Continuous Geometric Transformation Networks for Image Registration. [[PUB](https://proceedings.neurips.cc/paper/2019/hash/56f9f88906aebf4ad985aaec7fa01313-Abstract.html)]
- PRNet: Self-Supervised Learning for Partial-to-Partial Registration. [[PUB](https://proceedings.neurips.cc/paper/2019/hash/ebad33b3c9fa1d10327bb55f9e79e2f3-Abstract.html)]
- Recurrent Registration Neural Networks for Deformable Image Registration. [[PUB](https://proceedings.neurips.cc/paper/2019/hash/dd03de08bfdff4d8ab01117276564cc7-Abstract.html)]
- Volumetric Correspondence Networks for Optical Flow. [[PUB](https://proceedings.neurips.cc/paper/2019/hash/bbf94b34eb32268ada57a3be5062fe7d-Abstract.html)] [**`oth.`**]

### AAAI
- DDFlow: Learning Optical Flow with Unlabeled Data Distillation. [[PUB](https://doi.org/10.1609/aaai.v33i01.33018770)]
- Few-Shot Image and Sentence Matching via Gated Visual-Semantic Embedding. [[PUB](https://doi.org/10.1609/aaai.v33i01.33018489)] [**`data.`**]

### IJCAI
- Hallucinating Optical Flow Features for Video Classification. [[PUB](https://doi.org/10.24963/ijcai.2019/130)] [[CODE](https://github.com/YongyiTang92/MoNet-Features)] [**`oth.`**]
- Knowledge Aware Semantic Concept Expansion for Image-Text Matching. [[PUB](https://doi.org/10.24963/ijcai.2019/720)]
- Multi-Level Visual-Semantic Alignments with Relation-Wise Dual Attention Network for Image and Text Matching. [[PUB](https://doi.org/10.24963/ijcai.2019/111)] [**`data.`**]
- Position Focused Attention Network for Image-Text Matching. [[PUB](https://doi.org/10.24963/ijcai.2019/526)]

### TPAMI
- Depth from a Light Field Image with Learning-Based Matching Costs. [[PUB](https://doi.org/10.1109/TPAMI.2018.2794979)]
- Efficient Registration of High-Resolution Feature Enhanced Point Clouds. [[PUB](https://doi.org/10.1109/TPAMI.2018.2831670)]
- Flow Fields: Dense Correspondence Fields for Highly Accurate Large Displacement Optical Flow Estimation. [[PUB](https://doi.org/10.1109/TPAMI.2018.2859970)] [**`oth.`**]
- Learning Two-Branch Neural Networks for Image-Text Matching Tasks. [[PUB](https://doi.org/10.1109/TPAMI.2018.2797921)]

### IJCV
- Cross-Domain Image Matching with Deep Feature Maps. [[PUB](https://doi.org/10.1007/s11263-018-01143-3)]
- Fast Diffeomorphic Image Registration via Fourier-Approximated Lie Algebras. [[PUB](https://doi.org/10.1007/s11263-018-1099-x)]
- Robust and Optimal Registration of Image Sets and Structured Scenes via Sum-of-Squares Polynomials. [[PUB](https://doi.org/10.1007/s11263-018-1114-2)]

### TMI
- 3D Multi-Resolution Optical Flow Analysis of Cardiovascular Pulse Propagation in Human Brain. [[PUB](https://doi.org/10.1109/TMI.2019.2904762)]
- A Global Method for Non-Rigid Registration of Cell Nuclei in Live Cell Time-Lapse Images. [[PUB](https://doi.org/10.1109/TMI.2019.2901918)]
- A Statistical Model for Rigid Image Registration Performance: The Influence of Soft-Tissue Deformation as a Confounding Noise Source. [[PUB](https://doi.org/10.1109/TMI.2019.2907868)]
- An Efficient Preconditioner for Stochastic Gradient Descent Optimization of Image Registration. [[PUB](https://doi.org/10.1109/TMI.2019.2897943)]
- Assessing Reliability of Myocardial Blood Flow After Motion Correction With Dynamic PET Using a Bayesian Framework. [[PUB](https://doi.org/10.1109/TMI.2018.2881992)]
- Correlation-Weighted Sparse Representation for Robust Liver DCE-MRI Decomposition Registration. [[PUB](https://doi.org/10.1109/TMI.2019.2906493)]
- Deformable Image Registration Using Functions of Bounded Deformation. [[PUB](https://doi.org/10.1109/TMI.2019.2896170)]
- Learning a Probabilistic Model for Diffeomorphic Registration. [[PUB](https://doi.org/10.1109/TMI.2019.2897112)]
- Mosaic-Based Color-Transform Optimization for Lossy and Lossy-to-Lossless Compression of Pathology Whole-Slide Images. [[PUB](https://doi.org/10.1109/TMI.2018.2852685)]
- Motion Correction in Optical Resolution Photoacoustic Microscopy. [[PUB](https://doi.org/10.1109/TMI.2019.2893021)]
- Motion Quantification and Automated Correction in Clinical RSOM. [[PUB](https://doi.org/10.1109/TMI.2018.2883154)] [**`medi.`**]
- Pulmonary CT Registration Through Supervised Learning With Convolutional Neural Networks. [[PUB](https://doi.org/10.1109/TMI.2018.2878316)]
- Real-Time Deep Pose Estimation With Geodesic Loss for Image-to-Template Rigid Registration. [[PUB](https://doi.org/10.1109/TMI.2018.2866442)]
- RetinaMatch: Efficient Template Matching of Retina Images for Teleophthalmology. [[PUB](https://doi.org/10.1109/TMI.2019.2923466)]
- Robust Optical Flow Estimation in Cardiac Ultrasound Images Using a Sparse Representation. [[PUB](https://doi.org/10.1109/TMI.2018.2870947)]
- VoxelMorph: A Learning Framework for Deformable Medical Image Registration. [[PUB](https://doi.org/10.1109/TMI.2019.2897538)] [[CODE](https://github.com/voxelmorph/voxelmorph)]

### MIA
- A deep learning framework for unsupervised affine and deformable image registration. [[PUB](https://doi.org/10.1016/j.media.2018.11.010)]
- A gradient-based optical-flow cardiac motion estimation method for cine and tagged MR images. [[PUB](https://doi.org/10.1016/j.media.2019.06.016)]
- Adversarial learning for mono- or multi-modal registration. [[PUB](https://doi.org/10.1016/j.media.2019.101545)]
- Automatic segmentation of prostate MRI using convolutional neural networks: Investigating the impact of network architecture on the accuracy of volume measurement and MRI-ultrasound registration. [[PUB](https://doi.org/10.1016/j.media.2019.101558)]
- BIRNet: Brain image registration using dual-supervised fully convolutional networks. [[PUB](https://doi.org/10.1016/j.media.2019.03.006)]
- Breast MRI and X-ray mammography registration using gradient values. [[PUB](https://doi.org/10.1016/j.media.2019.02.013)] [**`medi.`**]
- Flow network tracking for spatiotemporal and periodic point matching: Applied to cardiac motion analysis. [[PUB](https://doi.org/10.1016/j.media.2019.04.007)]
- Hierarchical spherical deformation for cortical surface registration. [[PUB](https://doi.org/10.1016/j.media.2019.06.013)]
- Multiple-correlation similarity for block-matching based fast CT to ultrasound registration in liver interventions. [[PUB](https://doi.org/10.1016/j.media.2019.02.003)]
- Quantitative error prediction of medical image registration using regression forests. [[PUB](https://doi.org/10.1016/j.media.2019.05.005)] [**`medi.`**]
- Robust motion correction for cardiac T1 and ECV mapping using a T1 relaxation model approach. [[PUB](https://doi.org/10.1016/j.media.2018.12.004)]
- Surface-constrained volumetric registration for the early developing brain. [[PUB](https://doi.org/10.1016/j.media.2019.101540)] [**`medi.`**]
- The effect of motion correction interpolation on quantitative T1 mapping with MRI. [[PUB](https://doi.org/10.1016/j.media.2018.11.012)] [**`medi.`**]
- Universal atrial coordinates applied to visualisation, registration and construction of patient specific meshes. [[PUB](https://doi.org/10.1016/j.media.2019.04.004)] [**`medi.`**]
- Unsupervised learning of probabilistic diffeomorphic registration for images and surfaces. [[PUB](https://doi.org/10.1016/j.media.2019.07.006)]

### MICCAI
- A Cooperative Autoencoder for Population-Based Regularization of CNN Image Registration. [[PUB](https://doi.org/10.1007/978-3-030-32245-8_44)]
- A Hybrid Deep Learning Framework for Integrated Segmentation and Registration: Evaluation on Longitudinal White Matter Tract Changes. [[PUB](https://doi.org/10.1007/978-3-030-32248-9_72)]
- Adversarial Optimization for Joint Registration and Segmentation in Prostate CT Radiotherapy. [[PUB](https://doi.org/10.1007/978-3-030-32226-7_41)]
- Closing the Gap between Deep and Conventional Image Registration using Probabilistic Dense Displacement Networks. [[PUB](https://doi.org/10.1007/978-3-030-32226-7_6)] [[CODE](https://github.com/multimodallearning/pdd_net)] [**`medi.`**]
- Conditional Segmentation in Lieu of Image Registration. [[PUB](https://doi.org/10.1007/978-3-030-32245-8_45)]
- Deep Sequential Mosaicking of Fetoscopic Videos. [[PUB](https://doi.org/10.1007/978-3-030-32239-7_35)]
- DeepAtlas: Joint Semi-supervised Learning of Image Registration and Segmentation. [[PUB](https://doi.org/10.1007/978-3-030-32245-8_47)]
- Detection and Correction of Cardiac MRI Motion Artefacts During Reconstruction from k-space. [[PUB](https://doi.org/10.1007/978-3-030-32251-9_76)]
- Fast and Accurate Electron Microscopy Image Registration with 3D Convolution. [[PUB](https://doi.org/10.1007/978-3-030-32239-7_53)] [**`medi.`**]
- Fine-Scale Vessel Extraction in Fundus Images by Registration with Fluorescein Angiography. [[PUB](https://doi.org/10.1007/978-3-030-32239-7_86)] [**`medi.`**]
- Generalized Non-rigid Point Set Registration with Hybrid Mixture Models Considering Anisotropic Positional Uncertainties. [[PUB](https://doi.org/10.1007/978-3-030-32254-0_61)]
- Image-and-Spatial Transformer Networks for Structure-Guided Image Registration. [[PUB](https://doi.org/10.1007/978-3-030-32245-8_38)]
- Incompressible Image Registration Using Divergence-Conforming B-Splines. [[PUB](https://doi.org/10.1007/978-3-030-32245-8_49)]
- Landmark-Guided Deformable Image Registration for Supervised Autonomous Robotic Tumor Resection. [[PUB](https://doi.org/10.1007/978-3-030-32239-7_36)] [**`medi.`**]
- Linear Time Invariant Model Based Motion Correction (LiMo-MoCo) of Dynamic Radial Contrast Enhanced MRI. [[PUB](https://doi.org/10.1007/978-3-030-32245-8_48)]
- Markerless Image-to-Face Registration for Untethered Augmented Reality in Head and Neck Surgery. [[PUB](https://doi.org/10.1007/978-3-030-32254-0_27)] [**`medi.`**]
- mlVIRNET: Multilevel Variational Image Registration Network. [[PUB](https://doi.org/10.1007/978-3-030-32226-7_29)]
- Multimodal Data Registration for Brain Structural Association Networks. [[PUB](https://doi.org/10.1007/978-3-030-32245-8_42)] [**`medi.`**]
- On the Applicability of Registration Uncertainty. [[PUB](https://doi.org/10.1007/978-3-030-32245-8_46)] [**`medi.`**]
- Probabilistic Multilayer Regularization Network for Unsupervised 3D Brain Image Registration. [[PUB](https://doi.org/10.1007/978-3-030-32245-8_39)]
- Robust Non-negative Tensor Factorization, Diffeomorphic Motion Correction, and Functional Statistics to Understand Fixation in Fluorescence Microscopy. [[PUB](https://doi.org/10.1007/978-3-030-32239-7_73)]
- Surface-Volume Consistent Construction of Longitudinal Atlases for the Early Developing Brain. [[PUB](https://doi.org/10.1007/978-3-030-32245-8_90)] [**`medi.`**]
- Synthesis and Inpainting-Based MR-CT Registration for Image-Guided Thermal Ablation of Liver Tumors. [[PUB](https://doi.org/10.1007/978-3-030-32254-0_57)]
- TopAwaRe: Topology-Aware Registration. [[PUB](https://doi.org/10.1007/978-3-030-32245-8_41)] [**`medi.`**]
- Towards Fully Automatic X-Ray to CT Registration. [[PUB](https://doi.org/10.1007/978-3-030-32226-7_70)] [**`medi.`**]
- U-ReSNet: Ultimate Coupling of Registration and Segmentation with Deep Nets. [[PUB](https://doi.org/10.1007/978-3-030-32248-9_35)]
- Unsupervised Deformable Image Registration Using Cycle-Consistent CNN. [[PUB](https://doi.org/10.1007/978-3-030-32226-7_19)]

### IPMI
- Data-Driven Model Order Reduction for Diffeomorphic Image Registration. [[PUB](https://doi.org/10.1007/978-3-030-20351-1_54)] [**`medi.`**]
- DGR-Net: Deep Groupwise Registration of Multispectral Images. [[PUB](https://doi.org/10.1007/978-3-030-20351-1_55)]
- Real-Time 2D-3D Deformable Registration with Deep Learning and Application to Lung Radiotherapy Targeting. [[PUB](https://doi.org/10.1007/978-3-030-20351-1_20)]
- Unsupervised Deformable Registration for Multi-modal Images via Disentangled Representations. [[PUB](https://doi.org/10.1007/978-3-030-20351-1_19)]

### JBHI
- Accurate Segmentation and Registration of Skin Lesion Images to Evaluate Lesion Change. [[PUB](https://doi.org/10.1109/JBHI.2018.2825251)]
- Groupwise Multichannel Image Registration. [[PUB](https://doi.org/10.1109/JBHI.2018.2844361)]
- Intra-Slice Motion Correction of Intravascular OCT Images Using Deep Features. [[PUB](https://doi.org/10.1109/JBHI.2018.2878914)]
- Kidney Detection in 3-D Ultrasound Imagery via Shape-to-Volume Registration Based on Spatially Aligned Neural Network. [[PUB](https://doi.org/10.1109/JBHI.2018.2805777)]
- Nonrigid Image Registration Using Spatially Region-Weighted Correlation Ratio and GPU-Acceleration. [[PUB](https://doi.org/10.1109/JBHI.2018.2836380)]
- Weakly Supervised Learning of Metric Aggregations for Deformable Image Registration. [[PUB](https://doi.org/10.1109/JBHI.2018.2869700)]

### MM
- Cross-Reference Stitching Quality Assessment for 360° Omnidirectional Images. [[PUB](https://doi.org/10.1145/3343031.3350973)]
- Focus Your Attention: A Bidirectional Focal Attention Network for Image-Text Matching. [[PUB](https://doi.org/10.1145/3343031.3350869)] [**`data.`**]
- Learning Fragment Self-Attention Embeddings for Image-Text Matching. [[PUB](https://doi.org/10.1145/3343031.3350940)] [**`dep.`**]
- Matching Images and Text with Multi-modal Tensor Fusion and Re-ranking. [[PUB](https://doi.org/10.1145/3343031.3350875)] [**`data.`**]

### ICRA
- CELLO-3D: Estimating the Covariance of ICP in the Real World. [[PUB](https://export.arxiv.org/abs/1810.01470)] [**`pc.`**]
- Robust Generalized Point Set Registration Using Inhomogeneous Hybrid Mixture Models Via Expectation. [[PUB](https://ras.papercept.net/conferences/conferences/ICRA19/program/ICRA19_ContentListWeb_3.html)] [**`pc.`**]
- Robust low-overlap 3-D point cloud registration for outlier rejection. [[PUB](https://ieeexplore.ieee.org/abstract/document/8793857)] [[matlab](https://github.com/JStech/ICP)] [**`pc.`**]

### ACL
- A Strong and Robust Baseline for Text-Image Matching. [[PUB](https://doi.org/10.18653/v1/p19-2023)]

### CCS
- Detecting Fake Accounts in Online Social Networks at the Time of Registrations. [[PUB](https://doi.org/10.1145/3319535.3363198)] [**`data.`**]

### S&P
- Assessing the Effectiveness of Domain Blacklisting Against Malicious DNS Registrations. [[PUB](https://doi.org/10.1109/SPW.2019.00045)]

### TPDS
- A Performance Model for GPU Architectures that Considers On-Chip Resources: Application to Medical Image Registration. [[PUB](https://doi.org/10.1109/TPDS.2019.2905213)] [**`medi.`**]

### VLDB
- Panorama: A Data System for Unbounded Vocabulary Querying over Video. [[PUB](http://www.vldb.org/pvldb/vol13/p477-zhang.pdf)] [**`dep.`**] [**`oth.`**]

## 2018

### CVPR
- 3D Registration of Curves and Surfaces Using Local Differential Information. [[PUB](http://openaccess.thecvf.com/content_cvpr_2018/html/Raposo_3D_Registration_of_CVPR_2018_paper.html)]
- A Unifying Contrast Maximization Framework for Event Cameras, With Applications to Motion, Depth, and Optical Flow Estimation. [[PUB](http://openaccess.thecvf.com/content_cvpr_2018/html/Gallego_A_Unifying_Contrast_CVPR_2018_paper.html)] [**`oth.`**]
- An Unsupervised Learning Model for Deformable Medical Image Registration. [[PUB](http://openaccess.thecvf.com/content_cvpr_2018/html/Balakrishnan_An_Unsupervised_Learning_CVPR_2018_paper.html)]
- Automatic 3D Indoor Scene Modeling From Single Panorama. [[PUB](http://openaccess.thecvf.com/content_cvpr_2018/html/Yang_Automatic_3D_Indoor_CVPR_2018_paper.html)] [**`oth.`**]
- CNN Driven Sparse Multi-Level B-Spline Image Registration. [[PUB](http://openaccess.thecvf.com/content_cvpr_2018/html/Jiang_CNN_Driven_Sparse_CVPR_2018_paper.html)]
- CVM-Net: Cross-View Matching Network for Image-Based Ground-to-Aerial Geo-Localization. [[PUB](http://openaccess.thecvf.com/content_cvpr_2018/html/Hu_CVM-Net_Cross-View_Matching_CVPR_2018_paper.html)]
- Density Adaptive Point Set Registration. [[PUB](http://openaccess.thecvf.com/content_cvpr_2018/papers/Lawin_Density_Adaptive_Point_CVPR_2018_paper.pdf)] [[CODE](https://github.com/felja633/DARE)] [**`pc.`**]
- GeoNet: Unsupervised Learning of Dense Depth, Optical Flow and Camera Pose. [[PUB](http://openaccess.thecvf.com/content_cvpr_2018/html/Yin_GeoNet_Unsupervised_Learning_CVPR_2018_paper.html)]
- Inverse Composition Discriminative Optimization for Point Cloud Registration. [[PUB](http://openaccess.thecvf.com/content_cvpr_2018/papers/Vongkulbhisal_Inverse_Composition_Discriminative_CVPR_2018_paper.pdf)] [**`pc.`**]
- Learning Semantic Concepts and Order for Image and Sentence Matching. [[PUB](http://openaccess.thecvf.com/content_cvpr_2018/html/Huang_Learning_Semantic_Concepts_CVPR_2018_paper.html)]
- LiteFlowNet: A Lightweight Convolutional Neural Network for Optical Flow Estimation. [[PUB](http://openaccess.thecvf.com/content_cvpr_2018/html/Hui_LiteFlowNet_A_Lightweight_CVPR_2018_paper.html)]
- Memory Matching Networks for One-Shot Image Recognition. [[PUB](http://openaccess.thecvf.com/content_cvpr_2018/html/Cai_Memory_Matching_Networks_CVPR_2018_paper.html)] [**`dep.`**]
- Mix and Match Networks: Encoder-Decoder Alignment for Zero-Pair Image Translation. [[PUB](http://openaccess.thecvf.com/content_cvpr_2018/html/Wang_Mix_and_Match_CVPR_2018_paper.html)]
- Multi-Image Semantic Matching by Mining Consistent Features. [[PUB](http://openaccess.thecvf.com/content_cvpr_2018/html/Wang_Multi-Image_Semantic_Matching_CVPR_2018_paper.html)] [**`oth.`**]
- Occlusion Aware Unsupervised Learning of Optical Flow. [[PUB](http://openaccess.thecvf.com/content_cvpr_2018/html/Wang_Occlusion_Aware_Unsupervised_CVPR_2018_paper.html)]
- Optical Flow Guided Feature: A Fast and Robust Motion Representation for Video Action Recognition. [[PUB](http://openaccess.thecvf.com/content_cvpr_2018/html/Sun_Optical_Flow_Guided_CVPR_2018_paper.html)] [[CODE](https://github.com/kevin-ssy/Optical-Flow-Guided-Feature)]
- PWC-Net: CNNs for Optical Flow Using Pyramid, Warping, and Cost Volume. [[PUB](http://openaccess.thecvf.com/content_cvpr_2018/html/Sun_PWC-Net_CNNs_for_CVPR_2018_paper.html)]
- Supervision-by-Registration: An Unsupervised Approach to Improve the Precision of Facial Landmark Detectors. [[PUB](http://openaccess.thecvf.com/content_cvpr_2018/html/Dong_Supervision-by-Registration_An_Unsupervised_CVPR_2018_paper.html)]

### ECCV
- 3DFeat-Net: Weakly Supervised Local 3D Features for Point Cloud Registration. [[PUB](https://doi.org/10.1007/978-3-030-01267-0_37)] [[code-tensorflow](https://github.com/yewzijian/3DFeatNet)] [**`pc.`**] :fire:
- Conditional Prior Networks for Optical Flow. [[PUB](https://doi.org/10.1007/978-3-030-01267-0_17)] [[CODE](https://github.com/YanchaoYang/Conditional-Prior-Networks)]
- Contextual-Based Image Inpainting: Infer, Match, and Translate. [[PUB](https://doi.org/10.1007/978-3-030-01216-8_1)] [**`dep.`**]
- Deep Cross-Modal Projection Learning for Image-Text Matching. [[PUB](https://doi.org/10.1007/978-3-030-01246-5_42)]
- Efficient Dense Point Cloud Object Reconstruction Using Deformation Vector Fields. [[PUB](https://doi.org/10.1007/978-3-030-01258-8_31)] [**`pc.`**]
- Efficient Global Point Cloud Registration by Matching Rotation Invariant Features Through Translation Search. [[PUB](https://doi.org/10.1007/978-3-030-01258-8_28)] [**`pc.`**]
- HGMR: Hierarchical Gaussian Mixtures for Adaptive 3D Registration. [[PUB](https://doi.org/10.1007/978-3-030-01267-0_43)] [**`pc.`**]
- Learning and Matching Multi-View Descriptors for Registration of Point Clouds. [[PUB](https://doi.org/10.1007/978-3-030-01267-0_31)] [**`pc.`**]
- Object-Centered Image Stitching. [[PUB](https://doi.org/10.1007/978-3-030-01219-9_50)] [**`oth.`**]
- Occlusions, Motion and Depth Boundaries with a Generic Network for Disparity, Optical Flow or Scene Flow Estimation. [[PUB](https://doi.org/10.1007/978-3-030-01258-8_38)]
- Robust Image Stitching with Multiple Registrations. [[PUB](https://doi.org/10.1007/978-3-030-01216-8_4)]
- Robust Optical Flow in Rainy Scenes. [[PUB](https://doi.org/10.1007/978-3-030-01267-0_18)] [**`oth.`**]
- Stacked Cross Attention for Image-Text Matching. [[PUB](https://doi.org/10.1007/978-3-030-01225-0_13)] [**`data.`**]
- Structure-from-Motion-Aware PatchMatch for Adaptive Optical Flow Estimation. [[PUB](https://doi.org/10.1007/978-3-030-01237-3_35)] [**`oth.`**]
- Uncertainty Estimates and Multi-hypotheses Networks for Optical Flow. [[PUB](https://doi.org/10.1007/978-3-030-01234-2_40)]
- Unsupervised Learning of Multi-Frame Optical Flow with Occlusions. [[PUB](https://doi.org/10.1007/978-3-030-01270-0_42)]

### AAAI
- Dilated FCN for Multi-Agent 2D/3D Medical Image Registration. [[PUB](https://doi.org/10.1609/aaai.v32i1.11576)]
- Hierarchical Video Generation From Orthogonal Information: Optical Flow and Texture. [[PUB](https://doi.org/10.1609/aaai.v32i1.11881)]
- UnFlow: Unsupervised Learning of Optical Flow With a Bidirectional Census Loss. [[PUB](https://doi.org/10.1609/aaai.v32i1.12276)]

### IJCAI
- H-Net: Neural Network for Cross-domain Image Patch Matching. [[PUB](https://doi.org/10.24963/ijcai.2018/119)] [[CODE](https://github.com/Xylon-Sean/H-Net)]
- Layered Optical Flow Estimation Using a Deep Neural Network with a Soft Mask. [[PUB](https://doi.org/10.24963/ijcai.2018/163)]
- Point Set Registration for Unsupervised Bilingual Lexicon Induction. [[PUB](https://doi.org/10.24963/ijcai.2018/555)]

### TPAMI
- Collocation for Diffeomorphic Deformations in Medical Image Registration. [[PUB](https://doi.org/10.1109/TPAMI.2017.2730205)] [**`medi.`**]
- Guaranteed Outlier Removal for Point Cloud Registration with Correspondences. [[PUB](https://doi.org/10.1109/TPAMI.2017.2773482)] [**`pc.`**]
- Hierarchical Sparse Representation for Robust Image Registration. [[PUB](https://doi.org/10.1109/TPAMI.2017.2748125)]
- Multiresolution Search of the Rigid Motion Space for Intensity-Based Registration. [[PUB](https://doi.org/10.1109/TPAMI.2017.2654245)]

### IJCV
- Graph-Based Slice-to-Volume Deformable Registration. [[PUB](https://doi.org/10.1007/s11263-017-1040-8)] [**`medi.`**]
- Scale-Free Registrations in 3D: 7 Degrees of Freedom with Fourier Mellin SOFT Transforms. [[PUB](https://doi.org/10.1007/s11263-018-1067-5)]
- SDF-2-SDF Registration for Real-Time 3D Reconstruction from RGB-D Data. [[PUB](https://doi.org/10.1007/s11263-017-1057-z)] [**`pc.`**]
- What Makes Good Synthetic Training Data for Learning Disparity and Optical Flow Estimation?. [[PUB](https://doi.org/10.1007/s11263-018-1082-6)]

### TMI
- A Dual Tissue-Doppler Optical-Flow Method for Speckle Tracking Echocardiography at High Frame Rate. [[PUB](https://doi.org/10.1109/TMI.2018.2811483)]
- Assessment of Rigid Registration Quality Measures in Ultrasound-Guided Radiotherapy. [[PUB](https://doi.org/10.1109/TMI.2017.2755695)]
- Automated Registration of 3-D Knee Implant Models to Fluoroscopic Images Using Lipschitzian Optimization. [[PUB](https://doi.org/10.1109/TMI.2017.2773398)] [**`medi.`**]
- Automatic Multiorgan Segmentation via Multiscale Registration and Graph Cut. [[PUB](https://doi.org/10.1109/TMI.2018.2851780)]
- Cardiac Motion Correction for Helical CT Scan With an Ordinary Pitch. [[PUB](https://doi.org/10.1109/TMI.2018.2817594)] [**`medi.`**]
- Distortion Correction in Fetal EPI Using Non-Rigid Registration With a Laplacian Constraint. [[PUB](https://doi.org/10.1109/TMI.2017.2667227)] [**`medi.`**]
- Estimating Maximum Target Registration Error Under Uniform Restriction of Fiducial Localization Error in Image Guided System. [[PUB](https://doi.org/10.1109/TMI.2017.2776404)]
- Image Registration Based on Low Rank Matrix: Rank-Regularized SSD. [[PUB](https://doi.org/10.1109/TMI.2017.2744663)]
- Locally Affine Diffeomorphic Surface Registration and Its Application to Surgical Planning of Fronto-Orbital Advancement. [[PUB](https://doi.org/10.1109/TMI.2018.2816402)]
- Non-Rigid Contour-Based Registration of Cell Nuclei in 2-D Live Cell Microscopy Images Using a Dynamic Elasticity Model. [[PUB](https://doi.org/10.1109/TMI.2017.2734169)] [**`medi.`**]
- Online Robust Projective Dictionary Learning: Shape Modeling for MR-TRUS Registration. [[PUB](https://doi.org/10.1109/TMI.2017.2777870)] [**`medi.`**]
- Predicting CT Image From MRI Data Through Feature Matching With Learned Nonlinear Local Descriptors. [[PUB](https://doi.org/10.1109/TMI.2018.2790962)]
- Real-Time FEM-Based Registration of 3-D to 2.5-D Transrectal Ultrasound Images. [[PUB](https://doi.org/10.1109/TMI.2018.2810778)] [**`medi.`**]

### MIA
- A novel multi-atlas strategy with dense deformation field reconstruction for abdominal and thoracic multi-organ segmentation from computed tomography. [[PUB](https://doi.org/10.1016/j.media.2018.02.001)]
- A real-time and registration-free framework for dynamic shape instantiation. [[PUB](https://doi.org/10.1016/j.media.2017.11.009)] [**`medi.`**]
- A scale-space curvature matching algorithm for the reconstruction of complex proximal humeral fractures. [[PUB](https://doi.org/10.1016/j.media.2017.10.006)]
- Cerebrovascular network registration via an efficient attributed graph matching technique. [[PUB](https://doi.org/10.1016/j.media.2018.02.007)] [**`oth.`**]
- Equilibrated warping: Finite element image registration with finite strain equilibrium gap regularization. [[PUB](https://doi.org/10.1016/j.media.2018.07.007)]
- Fast elastic registration of soft tissues under large deformations. [[PUB](https://doi.org/10.1016/j.media.2017.12.006)]
- Group-wise similarity registration of point sets using Student&apos;s t-mixture model for statistical shape models. [[PUB](https://doi.org/10.1016/j.media.2017.11.012)]
- Intrasubject multimodal groupwise registration with the conditional template entropy. [[PUB](https://doi.org/10.1016/j.media.2018.02.003)] [**`medi.`**]
- Joint registration and synthesis using a probabilistic model for alignment of MRI and histological sections. [[PUB](https://doi.org/10.1016/j.media.2018.09.002)]
- SiSSR: Simultaneous subdivision surface registration for the quantification of cardiac function from computed tomography in canines. [[PUB](https://doi.org/10.1016/j.media.2018.03.009)]
- Slice-level diffusion encoding for motion and distortion correction. [[PUB](https://doi.org/10.1016/j.media.2018.06.008)] [**`medi.`**]
- Weakly-supervised convolutional neural networks for multimodal image registration. [[PUB](https://doi.org/10.1016/j.media.2018.07.002)]

### MICCAI
- A Comprehensive Approach for Learning-Based Fully-Automated Inter-slice Motion Correction for Short-Axis Cine Cardiac MR Image Stacks. [[PUB](https://doi.org/10.1007/978-3-030-00928-1_31)]
- Adversarial Deformation Regularization for Training Image Registration Neural Networks. [[PUB](https://doi.org/10.1007/978-3-030-00928-1_87)]
- Adversarial Similarity Network for Evaluating Image Alignment in Deep Learning Based Registration. [[PUB](https://doi.org/10.1007/978-3-030-00928-1_83)]
- Distribution Matching Losses Can Hallucinate Features in Medical Image Translation. [[PUB](https://doi.org/10.1007/978-3-030-00928-1_60)] [**`medi.`**]
- Efficient Groupwise Registration of MR Brain Images via Hierarchical Graph Set Shrinkage. [[PUB](https://doi.org/10.1007/978-3-030-00928-1_92)] [**`medi.`**]
- Efficient Laplace Approximation for Bayesian Registration Uncertainty Quantification. [[PUB](https://doi.org/10.1007/978-3-030-00928-1_99)] [**`medi.`**]
- Elastic Registration of Geodesic Vascular Graphs. [[PUB](https://doi.org/10.1007/978-3-030-00928-1_91)]
- Elastic Registration of Single Subject Task Based fMRI Signals. [[PUB](https://doi.org/10.1007/978-3-030-00931-1_18)]
- Fast Registration by Boundary Sampling and Linear Programming. [[PUB](https://doi.org/10.1007/978-3-030-00928-1_88)] [**`medi.`**]
- GDL-FIRE \text 4D : Deep Learning-Based Fast 4D CT Image Registration. [[PUB](https://doi.org/10.1007/978-3-030-00928-1_86)]
- Initialize Globally Before Acting Locally: Enabling Landmark-Free 3D US to MRI Registration. [[PUB](https://doi.org/10.1007/978-3-030-00928-1_93)]
- Left Ventricle Segmentation via Optical-Flow-Net from Short-Axis Cine MRI: Preserving the Temporal Coherence of Cardiac Motion. [[PUB](https://doi.org/10.1007/978-3-030-00937-3_70)]
- Model-Based Refinement of Nonlinear Registrations in 3D Histology Reconstruction. [[PUB](https://doi.org/10.1007/978-3-030-00934-2_17)] [**`medi.`**]
- Registration-Based Patient-Specific Musculoskeletal Modeling Using High Fidelity Cadaveric Template Model. [[PUB](https://doi.org/10.1007/978-3-030-00928-1_79)] [**`medi.`**]
- Registration-Free Infant Cortical Surface Parcellation Using Deep Convolutional Neural Networks. [[PUB](https://doi.org/10.1007/978-3-030-00931-1_77)]
- rfDemons: Resting fMRI-Based Cortical Surface Registration Using the BrainSync Transform. [[PUB](https://doi.org/10.1007/978-3-030-00931-1_23)]
- Soft-Body Registration of Pre-operative 3D Models to Intra-operative RGBD Partial Body Scans. [[PUB](https://doi.org/10.1007/978-3-030-00937-3_5)] [**`medi.`**]
- Towards Accurate and Complete Registration of Coronary Arteries in CTA Images. [[PUB](https://doi.org/10.1007/978-3-030-00934-2_47)] [**`medi.`**]
- Unsupervised Learning for Fast Probabilistic Diffeomorphic Registration. [[PUB](https://doi.org/10.1007/978-3-030-00928-1_82)]

### 3DV
- PCN: Point Completion Network. [[PUB](https://arxiv.org/abs/1808.00671)] [[code-tensorflow](https://github.com/TonythePlaneswalker/pcn)] [**`pc.`**] :fire:

### ICRA
- A General Framework for Flexible Multi-Cue Photometric Point Cloud Registration. [[PUB](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=8461049)] [**`pc.`**]
- Robust Generalized Point Cloud Registration Using Hybrid Mixture Model. [[PUB](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=8460825)] [**`pc.`**]

### IROS
- Dynamic Scaling Factors of Covariances for Accurate 3D Normal Distributions Transform Registration. [[PUB](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=8593839)] [**`pc.`**]
- PCAOT: A Manhattan Point Cloud Registration Method Towards Large Rotation and Small Overlap. [[PUB](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=8594514)] [**`pc.`**]
- Robust Generalized Point Cloud Registration with Expectation Maximization Considering Anisotropic Positional Uncertainties. [[PUB](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=8593558)] [**`pc.`**]

### IEEE Access
- Multi-temporal Remote Sensing Image Registration Using Deep Convolutional Features. [[PUB](https://ieeexplore.ieee.org/document/8404075)] [[CODE](https://github.com/yzhq97/cnn-registration)] [**`rs.`**] :fire:

### COLING
- Incorporating Image Matching Into Knowledge Acquisition for Event-Oriented Relation Recognition. [[PUB](https://aclanthology.org/C18-1015/)] [**`oth.`**]

### WWW
- MemeSequencer: Sparse Matching for Embedding Image Macros. [[PUB](https://doi.org/10.1145/3178876.3186021)]

## 2017

### CVPR
- 3D Point Cloud Registration for Localization using a Deep Neural Network Auto-Encoder. [[PUB](https://doi.org/10.1109/CVPR.2017.265)] [[CODE](https://github.com/gilbaz/LORAX)] [**`pc.`**]
- 3DMatch: Learning Local Geometric Descriptors from RGB-D Reconstructions. [[PUB](http://openaccess.thecvf.com/content_cvpr_2017/papers/Zeng_3DMatch_Learning_Local_CVPR_2017_paper.pdf)] [[CODE](https://github.com/andyzeng/3dmatch-toolbox)] [**`pc.`**] [**`data.`**] :fire: :star:
- A Combinatorial Solution to Non-Rigid 3D Shape-to-Image Matching. [[PUB](https://doi.org/10.1109/CVPR.2017.157)] [**`oth.`**]
- A General Framework for Curve and Surface Comparison and Registration with Oriented Varifolds. [[PUB](https://doi.org/10.1109/CVPR.2017.487)]
- Accurate Optical Flow via Direct Cost Volume Processing. [[PUB](https://doi.org/10.1109/CVPR.2017.615)] [**`oth.`**]
- CNN-Based Patch Matching for Optical Flow with Thresholded Hinge Embedding Loss. [[PUB](https://doi.org/10.1109/CVPR.2017.290)]
- Convex Global 3D Registration with Lagrangian Duality. [[PUB](https://doi.org/10.1109/CVPR.2017.595)] [**`pc.`**]
- Cross-View Image Matching for Geo-Localization in Urban Environments. [[PUB](https://doi.org/10.1109/CVPR.2017.216)]
- Discriminative Optimization: Theory and Applications to Point Cloud Registration. [[PUB](https://doi.org/10.1109/CVPR.2017.423)] [**`pc.`**]
- Fine-to-Coarse Global Registration of RGB-D Scans. [[PUB](https://doi.org/10.1109/CVPR.2017.705)]
- FlowNet 2.0: Evolution of Optical Flow Estimation with Deep Networks. [[PUB](https://doi.org/10.1109/CVPR.2017.179)]
- Group-Wise Point-Set Registration Based on Rényi&apos;s Second Order Entropy. [[PUB](https://doi.org/10.1109/CVPR.2017.263)] [**`oth.`**]
- Group-Wise Point-Set Registration Based on Rényi's Second Order Entropy. [[PUB](https://ieeexplore.ieee.org/document/8099746)]
- Instance-Aware Image and Sentence Matching with Selective Multimodal LSTM. [[PUB](https://doi.org/10.1109/CVPR.2017.767)] [**`data.`**]
- InterpoNet, a Brain Inspired Neural Network for Optical Flow Dense Interpolation. [[PUB](https://doi.org/10.1109/CVPR.2017.674)]
- Joint Registration and Representation Learning for Unconstrained Face Identification. [[PUB](https://doi.org/10.1109/CVPR.2017.169)]
- Learning Deep Match Kernels for Image-Set Classification. [[PUB](https://doi.org/10.1109/CVPR.2017.661)] [**`dep.`**]
- Optical Flow Estimation Using a Spatial Pyramid Network. [[PUB](https://doi.org/10.1109/CVPR.2017.291)]
- Optical Flow in Mostly Rigid Scenes. [[PUB](https://doi.org/10.1109/CVPR.2017.731)] [**`oth.`**]
- Optical Flow Requires Multiple Strategies (but Only One Network). [[PUB](https://doi.org/10.1109/CVPR.2017.732)]
- Robust Interpolation of Correspondences for Large Displacement Optical Flow. [[PUB](https://doi.org/10.1109/CVPR.2017.509)] [**`oth.`**]
- Slow Flow: Exploiting High-Speed Cameras for Accurate and Diverse Optical Flow Reference Data. [[PUB](https://doi.org/10.1109/CVPR.2017.154)]
- Video2Shop: Exact Matching Clothes in Videos to Online Shopping Images. [[PUB](https://doi.ieeecomputersociety.org/10.1109/CVPR.2017.444)]

### ICCV
- Colored Point Cloud Registration Revisited. [[PUB](https://doi.org/10.1109/ICCV.2017.25)] [**`pc.`**]
- Deep Free-Form Deformation Network for Object-Mask Registration. [[PUB](https://ieeexplore.ieee.org/document/8237718)] [**`dep.`**]
- Fast Multi-image Matching via Density-Based Clustering. [[PUB](https://doi.ieeecomputersociety.org/10.1109/ICCV.2017.437)] [**`oth.`**]
- Joint Layout Estimation and Global Multi-view Registration for Indoor Reconstruction. [[PUB](https://doi.org/10.1109/ICCV.2017.27)] [**`pc.`**]
- Local-to-Global Point Cloud Registration Using a Dictionary of Viewpoint Descriptors. [[PUB](https://doi.org/10.1109/ICCV.2017.102)]
- MirrorFlow: Exploiting Symmetries in Joint Optical Flow and Occlusion Estimation. [[PUB](https://doi.org/10.1109/ICCV.2017.42)]
- Point Set Registration with Global-Local Correspondence and Transformation Estimation. [[PUB](https://doi.org/10.1109/ICCV.2017.291)]
- ProbFlow: Joint Optical Flow and Uncertainty Estimation. [[PUB](https://doi.org/10.1109/ICCV.2017.133)] [**`oth.`**]
- Progressive Large Scale-Invariant Image Matching in Scale Space. [[PUB](https://doi.org/10.1109/ICCV.2017.259)] [**`oth.`**]
- SegFlow: Joint Learning for Video Object Segmentation and Optical Flow. [[PUB](https://doi.org/10.1109/ICCV.2017.81)]
- Surface Registration via Foliation. [[PUB](https://doi.org/10.1109/ICCV.2017.107)] [**`pc.`**]

### AAAI
- An Artificial Agent for Robust Image Registration. [[PUB](https://doi.org/10.1609/aaai.v31i1.11230)]
- Non-Rigid Point Set Registration with Robust Transformation Estimation under Manifold Regularization. [[PUB](https://doi.org/10.1609/aaai.v31i1.11195)]
- Unsupervised Deep Learning for Optical Flow Estimation. [[PUB](https://doi.org/10.1609/aaai.v31i1.10723)]

### IJCAI
- Deep Optical Flow Estimation Via Multi-Scale Correspondence Structure Learning. [[PUB](https://doi.org/10.24963/ijcai.2017/488)]
- Image Matching via Loopy RNN. [[PUB](https://doi.org/10.24963/ijcai.2017/335)]

### TPAMI
- Efficient &amp; Effective Prioritized Matching for Large-Scale Image-Based Localization. [[PUB](https://doi.org/10.1109/TPAMI.2016.2611662)] [**`pc.`**]
- Hyperbolic Harmonic Mapping for Surface Registration. [[PUB](https://doi.org/10.1109/TPAMI.2016.2567398)]
- Image Registration and Change Detection under Rolling Shutter Motion Blur. [[PUB](https://doi.org/10.1109/TPAMI.2016.2630687)]
- Randomly Perturbed B-Splines for Nonrigid Image Registration. [[PUB](https://doi.org/10.1109/TPAMI.2016.2598344)]

### IJCV
- A Discrete MRF Framework for Integrated Multi-Atlas Registration and Segmentation. [[PUB](https://doi.org/10.1007/s11263-016-0925-2)]
- Automatic Registration of Images to Untextured Geometry Using Average Shading Gradients. [[PUB](https://doi.org/10.1007/s11263-017-1022-x)] [**`nat.`**]

### TMI
- A Novel Method of Cone Beam CT Projection Binning Based on Image Registration. [[PUB](https://doi.org/10.1109/TMI.2017.2690260)] [**`medi.`**]
- Block-Matching Distortion Correction of Echo-Planar Images With Opposite Phase Encoding Directions. [[PUB](https://doi.org/10.1109/TMI.2016.2646920)]
- Cardiac Image Reconstruction via Nonlinear Motion Correction Based on Partial Angle Reconstructed Images. [[PUB](https://doi.org/10.1109/TMI.2017.2654508)] [**`medi.`**]
- Direct Parametric Reconstruction With Joint Motion Estimation/Correction for Dynamic Brain PET Data. [[PUB](https://doi.org/10.1109/TMI.2016.2594150)]
- Dynamic 2-D/3-D Rigid Registration Framework Using Point-To-Plane Correspondence Model. [[PUB](https://doi.org/10.1109/TMI.2017.2702100)] [**`medi.`**]
- Effects of Image Quality on the Fundamental Limits of Image Registration Accuracy. [[PUB](https://doi.org/10.1109/TMI.2017.2725644)] [**`medi.`**]
- Estimation of Large Motion in Lung CT by Integrating Regularized Keypoint Correspondences into Dense Deformable Registration. [[PUB](https://doi.org/10.1109/TMI.2017.2691259)]
- Improving Registration Robustness for Image-Guided Liver Surgery in a Novel Human-to-Phantom Data Framework. [[PUB](https://doi.org/10.1109/TMI.2017.2668842)] [**`medi.`**]
- Isotropic Total Variation Regularization of Displacements in Parametric Image Registration. [[PUB](https://doi.org/10.1109/TMI.2016.2610583)]
- Longitudinal Analysis of Pre-Term Neonatal Cerebral Ventricles From 3D Ultrasound Images Using Spatial-Temporal Deformable Registration. [[PUB](https://doi.org/10.1109/TMI.2016.2643635)]
- PET Image Reconstruction and Deformable Motion Correction Using Unorganized Point Clouds. [[PUB](https://doi.org/10.1109/TMI.2017.2675989)]
- Phase Vector Incompressible Registration Algorithm for Motion Estimation From Tagged Magnetic Resonance Images. [[PUB](https://doi.org/10.1109/TMI.2017.2723021)]
- PVR: Patch-to-Volume Reconstruction for Large Area Motion Correction of Fetal MRI. [[PUB](https://doi.org/10.1109/TMI.2017.2737081)]
- Quantifying Registration Uncertainty With Sparse Bayesian Modelling. [[PUB](https://doi.org/10.1109/TMI.2016.2623608)] [**`medi.`**]
- Robust 2-D-3-D Registration Optimization for Motion Compensation During 3-D TRUS-Guided Biopsy Using Learned Prostate Motion Data. [[PUB](https://doi.org/10.1109/TMI.2017.2703150)]
- Sparse 3D Radon Space Rigid Registration of CT Scans: Method and Validation Study. [[PUB](https://doi.org/10.1109/TMI.2016.2615653)] [**`medi.`**]

### MIA
- 3D/2D Registration with superabundant vessel reconstruction for cardiac resynchronization therapy. [[PUB](https://doi.org/10.1016/j.media.2017.08.001)]
- A hybrid patient-specific biomechanical model based image registration method for the motion estimation of lungs. [[PUB](https://doi.org/10.1016/j.media.2017.04.003)]
- A tree-matching algorithm: Application to airways in CT images of subjects with the acute respiratory distress syndrome. [[PUB](https://doi.org/10.1016/j.media.2016.06.020)] [**`medi.`**]
- Cross contrast multi-channel image registration using image synthesis for MR brain images. [[PUB](https://doi.org/10.1016/j.media.2016.10.005)] [**`medi.`**]
- Dual-core steered non-rigid registration for multi-modal images via bi-directional image synthesis. [[PUB](https://doi.org/10.1016/j.media.2017.05.004)]
- Feature-based multi-resolution registration of immunostained serial sections. [[PUB](https://doi.org/10.1016/j.media.2016.07.010)]
- Guiding multimodal registration with learned optimization updates. [[PUB](https://doi.org/10.1016/j.media.2017.05.002)]
- Involuntary eye motion correction in retinal optical coherence tomography: Hardware or software solution?. [[PUB](https://doi.org/10.1016/j.media.2017.02.002)]
- Learning Non-rigid Deformations for Robust, Constrained Point-based Registration in Image-Guided MR-TRUS Prostate Intervention. [[PUB](https://doi.org/10.1016/j.media.2017.04.001)]
- Motion-robust parameter estimation in abdominal diffusion-weighted MRI by simultaneous image registration and model estimation. [[PUB](https://doi.org/10.1016/j.media.2017.04.006)] [**`medi.`**]
- MR-based respiratory and cardiac motion correction for PET imaging. [[PUB](https://doi.org/10.1016/j.media.2017.08.002)] [**`medi.`**]
- Multiresolution eXtended Free-Form Deformations (XFFD) for non-rigid registration with discontinuous transforms. [[PUB](https://doi.org/10.1016/j.media.2016.10.008)]
- Registration and fusion quantification of augmented reality based nasal endoscopic surgery. [[PUB](https://doi.org/10.1016/j.media.2017.08.003)] [**`medi.`**]
- Segmentation of lumen and outer wall of abdominal aortic aneurysms from 3D black-blood MRI with a registration based geodesic active contour model. [[PUB](https://doi.org/10.1016/j.media.2017.05.005)] [**`medi.`**]
- Slice-to-volume medical image registration: A survey. [[PUB](https://doi.org/10.1016/j.media.2017.04.010)]
- Sparse Bayesian registration of medical images for self-tuning of parameters and spatially adaptive parametrization of displacements. [[PUB](https://doi.org/10.1016/j.media.2016.09.008)]
- Stochastic optimization with randomized smoothing for image registration. [[PUB](https://doi.org/10.1016/j.media.2016.07.003)]
- Vascular image registration techniques: A living review. [[PUB](https://doi.org/10.1016/j.media.2016.05.005)]

### MICCAI
- 4D Infant Cortical Surface Atlas Construction Using Spherical Patch-Based Sparse Representation. [[PUB](https://doi.org/10.1007/978-3-319-66182-7_7)]
- \ell _2 Similarity Metrics for Diffusion Multi-Compartment Model Images Registration. [[PUB](https://doi.org/10.1007/978-3-319-66182-7_30)] [**`medi.`**]
- A Large Deformation Diffeomorphic Approach to Registration of CLARITY Images via Mutual Information. [[PUB](https://doi.org/10.1007/978-3-319-66182-7_32)] [**`medi.`**]
- A Localized Statistical Motion Model as a Reproducing Kernel for Non-rigid Image Registration. [[PUB](https://doi.org/10.1007/978-3-319-66185-8_30)] [**`medi.`**]
- Accurate Correspondence of Cone Photoreceptor Neurons in the Human Eye Using Graph Matching Applied to Longitudinal Adaptive Optics Images. [[PUB](https://doi.org/10.1007/978-3-319-66185-8_18)]
- Deformable Image Registration Based on Similarity-Steered CNN Regression. [[PUB](https://doi.org/10.1007/978-3-319-66182-7_35)]
- Deformable Registration of a Preoperative 3D Liver Volume to a Laparoscopy Image Using Contour and Shading Cues. [[PUB](https://doi.org/10.1007/978-3-319-66182-7_38)] [**`medi.`**]
- Directional Averages for Motion Segmentation in Discontinuity Preserving Image Registration. [[PUB](https://doi.org/10.1007/978-3-319-66182-7_29)] [**`medi.`**]
- Dynamic Field Mapping and Motion Correction Using Interleaved Double Spin-Echo Diffusion MRI. [[PUB](https://doi.org/10.1007/978-3-319-66182-7_60)] [**`medi.`**]
- Efficient Deformable Motion Correction for 3-D Abdominal MRI Using Manifold Regression. [[PUB](https://doi.org/10.1007/978-3-319-66185-8_31)] [**`medi.`**]
- Fully Automated Segmentation-Based Respiratory Motion Correction of Multiplanar Cardiac Magnetic Resonance Images for Large-Scale Datasets. [[PUB](https://doi.org/10.1007/978-3-319-66185-8_38)] [**`medi.`**]
- Generalised Coherent Point Drift for Group-Wise Registration of Multi-dimensional Point Sets. [[PUB](https://doi.org/10.1007/978-3-319-66182-7_36)]
- Graph-Constrained Sparse Construction of Longitudinal Diffusion-Weighted Infant Atlases. [[PUB](https://doi.org/10.1007/978-3-319-66182-7_6)] [**`medi.`**]
- Groupwise Registration of MR Brain Images Containing Tumors via Spatially Constrained Low-Rank Based Image Recovery. [[PUB](https://doi.org/10.1007/978-3-319-66185-8_45)] [**`medi.`**]
- Improving Functional MRI Registration Using Whole-Brain Functional Correlation Tensors. [[PUB](https://doi.org/10.1007/978-3-319-66182-7_48)]
- Locally Affine Diffeomorphic Surface Registration for Planning of Metopic Craniosynostosis Surgery. [[PUB](https://doi.org/10.1007/978-3-319-66185-8_54)]
- Multimodal Image Registration with Deep Context Reinforcement Learning. [[PUB](https://doi.org/10.1007/978-3-319-66182-7_28)]
- Nonrigid Image Registration Using Multi-scale 3D Convolutional Neural Networks. [[PUB](https://doi.org/10.1007/978-3-319-66182-7_27)]
- Optimal Transport for Diffeomorphic Registration. [[PUB](https://doi.org/10.1007/978-3-319-66182-7_34)] [**`medi.`**]
- Parameter Sensitivity Analysis in Medical Image Registration Algorithms Using Polynomial Chaos Expansions. [[PUB](https://doi.org/10.1007/978-3-319-66182-7_39)] [**`medi.`**]
- Precise Ultrasound Bone Registration with Learning-Based Segmentation and Speed of Sound Calibration. [[PUB](https://doi.org/10.1007/978-3-319-66185-8_77)]
- Robust Non-rigid Registration Through Agent-Based Action Learning. [[PUB](https://doi.org/10.1007/978-3-319-66182-7_40)] [**`medi.`**]
- Selecting the Optimal Sequence for Deformable Registration of Microscopy Image Sequences Using Two-Stage MST-based Clustering Algorithm. [[PUB](https://doi.org/10.1007/978-3-319-66182-7_41)] [**`medi.`**]
- SVF-Net: Learning Deformable Image Registration Using Shape Matching. [[PUB](https://doi.org/10.1007/978-3-319-66182-7_31)] [**`medi.`**]
- Training CNNs for Image Registration from Few Samples with Model-based Data Augmentation. [[PUB](https://doi.org/10.1007/978-3-319-66182-7_26)] [**`medi.`**]

### IPMI
- Frequency Diffeomorphisms for Efficient Image Registration. [[PUB](https://doi.org/10.1007/978-3-319-59050-9_44)]
- Orthotropic Thin Shell Elasticity Estimation for Surface Registration. [[PUB](https://doi.org/10.1007/978-3-319-59050-9_39)]

### JBHI
- An Open Benchmark Challenge for Motion Correction of Myocardial Perfusion MRI. [[PUB](https://doi.org/10.1109/JBHI.2016.2597145)]
- Deformable Registration-Based Super-resolution for Isotropic Reconstruction of 4-D MRI Volumes. [[PUB](https://doi.org/10.1109/JBHI.2017.2681688)]
- MRI to CT Prostate Registration for Improved Targeting in Cancer External Beam Radiotherapy. [[PUB](https://doi.org/10.1109/JBHI.2016.2581881)]

### MM
- An Experimental Study of Markerless Image Registration Methods on Varying Quality of Images for Augmented Reality Applications. [[PUB](https://doi.org/10.1145/3126686.3126759)]
- Deep Matching and Validation Network: An End-to-End Solution to Constrained Image Splicing Localization and Detection. [[PUB](https://doi.org/10.1145/3123266.3123411)] [**`dep.`**]

### ICRA
- Using 2 point+normal sets for fast registration of point clouds with small overlap. [[PUB](https://ieeexplore.ieee.org/document/7989664)] [**`pc.`**]

### EuroSys
- Mosaic: Processing a Trillion-Edge Graph on a Single Machine. [[PUB](https://doi.org/10.1145/3064176.3064191)] [**`oth.`**]

### KDD
- Evaluating U.S. Electoral Representation with a Joint Statistical Model of Congressional Roll-Calls, Legislative Text, and Voter Registration Data. [[PUB](https://doi.org/10.1145/3097983.3098151)]

### USENIX Security
- Game of Registrars: An Empirical Analysis of Post-Expiration Domain Name Takeovers. [[PUB](https://www.usenix.org/conference/usenixsecurity17/technical-sessions/presentation/lauinger)]

## 2016

### CVPR
- 3D Part-Based Sparse Tracker with Automatic Synchronization and Registration. [[PUB](https://doi.org/10.1109/CVPR.2016.160)] [**`data.`**]
- A Large Dataset to Train Convolutional Networks for Disparity, Optical Flow, and Scene Flow Estimation. [[PUB](https://doi.org/10.1109/CVPR.2016.438)]
- A Probabilistic Framework for Color-Based Point Set Registration. [[PUB](https://doi.org/10.1109/CVPR.2016.201)]
- Context-Aware Gaussian Fields for Non-rigid Point Set Registration. [[PUB](https://doi.org/10.1109/CVPR.2016.626)] [**`pc.`**]
- Efficient 3D Room Shape Recovery from a Single Panorama. [[PUB](https://doi.org/10.1109/CVPR.2016.585)]
- Efficient Coarse-to-Fine Patch Match for Large Displacement Optical Flow. [[PUB](https://doi.org/10.1109/CVPR.2016.615)] [**`oth.`**]
- Full Flow: Optical Flow Estimation By Global Optimization over Regular Grids. [[PUB](https://doi.org/10.1109/CVPR.2016.509)] [**`oth.`**]
- Geospatial Correspondences for Multimodal Registration. [[PUB](https://doi.org/10.1109/CVPR.2016.550)]
- Globally Optimal Rigid Intensity Based Registration: A Fast Fourier Domain Approach. [[PUB](https://doi.org/10.1109/CVPR.2016.639)]
- Gravitational Approach for Point Set Registration. [[PUB](https://doi.org/10.1109/CVPR.2016.625)] [**`pc.`**]
- Learning to Match Aerial Images with Deep Attentive Architectures. [[PUB](https://doi.org/10.1109/CVPR.2016.385)]
- Optical Flow with Semantic Segmentation and Localized Layers. [[PUB](https://doi.org/10.1109/CVPR.2016.422)]
- PatchBatch: A Batch Augmented Loss for Optical Flow. [[PUB](https://doi.org/10.1109/CVPR.2016.459)]
- Robust Optical Flow Estimation of Double-Layer Images under Transparency or Reflection. [[PUB](https://doi.org/10.1109/CVPR.2016.157)] [**`oth.`**]
- Simultaneous Optical Flow and Intensity Estimation from an Event Camera. [[PUB](https://doi.org/10.1109/CVPR.2016.102)] [**`oth.`**]

### ECCV
- A Distance for HMMs Based on Aggregated Wasserstein Metric and State Registration. [[PUB](https://doi.org/10.1007/978-3-319-46466-4_27)]
- Exploiting Semantic Information and Deep Matching for Optical Flow. [[PUB](https://doi.org/10.1007/978-3-319-46466-4_10)] [**`oth.`**]
- Fast Global Registration. [[PUB](https://doi.org/10.1007/978-3-319-46475-6_47)] [CODE](https://github.com/intel-isl/FastGlobalRegistration)
- Fast Optical Flow Using Dense Inverse Search. [[PUB](https://doi.org/10.1007/978-3-319-46493-0_29)] [**`oth.`**]
- Global Registration of 3D Point Sets via LRS Decomposition. [[PUB](https://doi.org/10.1007/978-3-319-46493-0_30)] [**`pc.`**]
- Guided Matching Based on Statistical Optical Flow for Fast and Robust Correspondence Analysis. [[PUB](https://doi.org/10.1007/978-3-319-46478-7_7)] [**`oth.`**]
- Image Co-segmentation Using Maximum Common Subgraph Matching and Region Co-growing. [[PUB](https://doi.org/10.1007/978-3-319-46466-4_44)] [**`oth.`**]
- Learning Image Matching by Simply Watching Video. [[PUB](https://doi.org/10.1007/978-3-319-46466-4_26)]
- Matching Handwritten Document Images. [[PUB](https://doi.org/10.1007/978-3-319-46448-0_46)] [**`dep.`**]
- Natural Image Stitching with the Global Similarity Prior. [[PUB](https://doi.org/10.1007/978-3-319-46454-1_12)]
- Resonant Deformable Matching: Simultaneous Registration and Reconstruction. [[PUB](https://doi.org/10.1007/978-3-319-46466-4_4)]
- SEAGULL: Seam-Guided Local Alignment for Parallax-Tolerant Image Stitching. [[PUB](https://doi.org/10.1007/978-3-319-46487-9_23)] [**`oth.`**]
- Shape Acquisition and Registration for 3D Endoscope Based on Grid Pattern Projection. [[PUB](https://doi.org/10.1007/978-3-319-46466-4_24)]
- Similarity Registration Problems for 2D/3D Ultrasound Calibration. [[PUB](https://doi.org/10.1007/978-3-319-46466-4_11)] [**`medi.`**]

### AAAI
- Text Matching as Image Recognition. [[PUB](https://doi.org/10.1609/aaai.v30i1.10341)] [**`dep.`**]

### IJCAI
- A Novel Feature Matching Strategy for Large Scale Image Retrieval. [[PUB](http://www.ijcai.org/Abstract/16/293)]
- Precision Instrument Targeting via Image Registration for the Mars 2020 Rover. [[PUB](http://www.ijcai.org/Abstract/16/474)]

### TPAMI
- A Stochastic Approach to Diffeomorphic Point Set Registration with Landmark Constraints. [[PUB](https://doi.org/10.1109/TPAMI.2015.2448102)] [**`pc.`**]
- Fast Rotation Search with Stereographic Projections for 3D Registration. [[PUB](https://doi.org/10.1109/TPAMI.2016.2517636)] [**`pc.`**]
- Go-ICP: A Globally Optimal Solution to 3D ICP Point-Set Registration. [[PUB](https://doi.org/10.1109/TPAMI.2015.2513405)] [CODE](https://github.com/yangjiaolong/Go-ICP) [**`pc.`**]
- Higher-Order Graph Principles towards Non-Rigid Surface Registration. [[PUB](https://doi.org/10.1109/TPAMI.2016.2528240)]
- Scalable Feature Matching by Dual Cascaded Scalar Quantization for Image Retrieval. [[PUB](https://doi.org/10.1109/TPAMI.2015.2430329)] [**`data.`**]

### IJCV
- Erratum to: Image Search with Selective Match Kernels: Aggregation Across Single and Multiple Images. [[PUB](https://doi.org/10.1007/s11263-015-0837-6)]
- Image Search with Selective Match Kernels: Aggregation Across Single and Multiple Images. [[PUB](https://doi.org/10.1007/s11263-015-0810-4)]
- ROML: A Robust Feature Correspondence Approach for Matching Objects in A Set of Images. [[PUB](https://doi.org/10.1007/s11263-015-0858-1)] [**`pc.`**]

### TMI
- A CNN Regression Approach for Real-Time 2D/3D Registration. [[PUB](https://doi.org/10.1109/TMI.2016.2521800)]
- A New Approach to Evaluate Drug Treatment Response of Ovarian Cancer Patients Based on Deformable Image Registration. [[PUB](https://doi.org/10.1109/TMI.2015.2473823)]
- Abnormality Detection via Iterative Deformable Registration and Basis-Pursuit Decomposition. [[PUB](https://doi.org/10.1109/TMI.2016.2538998)]
- Anatomical Image Registration Using Volume Conservation to Assess Cardiac Deformation From 3D Ultrasound Recordings. [[PUB](https://doi.org/10.1109/TMI.2015.2479556)] [**`medi.`**]
- Confidence Estimation for Medical Image Registration Based On Stereo Confidences. [[PUB](https://doi.org/10.1109/TMI.2015.2481609)]
- Consistent Spatial-Temporal Longitudinal Atlas Construction for Developing Infant Brains. [[PUB](https://doi.org/10.1109/TMI.2016.2587628)] [**`medi.`**]
- Fast Automatic Step Size Estimation for Gradient Descent Optimization of Image Registration. [[PUB](https://doi.org/10.1109/TMI.2015.2476354)]
- Image Registration Based on Autocorrelation of Local Structure. [[PUB](https://doi.org/10.1109/TMI.2015.2455416)] [**`medi.`**]
- Improving the Accuracy of Registration-Based Biomechanical Analysis: A Finite Element Approach to Lung Regional Strain Quantification. [[PUB](https://doi.org/10.1109/TMI.2015.2483744)] [**`medi.`**]
- Kernel Bundle Diffeomorphic Image Registration Using Stationary Velocity Fields and Wendland Basis Functions. [[PUB](https://doi.org/10.1109/TMI.2015.2511062)] [**`medi.`**]
- MIND Demons: Symmetric Diffeomorphic Deformable Registration of MR and CT for Image-Guided Spine Surgery. [[PUB](https://doi.org/10.1109/TMI.2016.2576360)]
- Motion-Robust Diffusion-Weighted Brain MRI Reconstruction Through Slice-Level Registration-Based Motion Tracking. [[PUB](https://doi.org/10.1109/TMI.2016.2555244)]
- Multi-Objective Memetic Search for Robust Motion and Distortion Correction in Diffusion MRI. [[PUB](https://doi.org/10.1109/TMI.2016.2557580)]
- Multiple Kernel Point Set Registration. [[PUB](https://doi.org/10.1109/TMI.2015.2511063)]
- Non-Parametric Bayesian Registration (NParBR) of Body Tumors in DCE-MRI Data. [[PUB](https://doi.org/10.1109/TMI.2015.2506338)]
- Real-Time Automatic Artery Segmentation, Reconstruction and Registration for Ultrasound-Guided Regional Anaesthesia of the Femoral Nerve. [[PUB](https://doi.org/10.1109/TMI.2015.2494160)]
- Registration-Based Morphometry for Shape Analysis of the Bones of the Human Wrist. [[PUB](https://doi.org/10.1109/TMI.2015.2476817)]
- Towards Personalized Statistical Deformable Model and Hybrid Point Matching for Robust MR-TRUS Registration. [[PUB](https://doi.org/10.1109/TMI.2015.2485299)]
- Visualization of Deformable Image Registration Quality Using Local Image Dissimilarity. [[PUB](https://doi.org/10.1109/TMI.2016.2560942)]

### MIA
- A self-calibrating approach for the segmentation of retinal vessels by template matching and contour reconstruction. [[PUB](https://doi.org/10.1016/j.media.2015.12.003)] [**`medi.`**]
- A survey of medical image registration - under review. [[PUB](https://doi.org/10.1016/j.media.2016.06.030)]
- Advances and challenges in deformable image registration: From image fusion to complex motion modelling. [[PUB](https://doi.org/10.1016/j.media.2016.06.031)]
- Deformable image registration by combining uncertainty estimates from supervoxel belief propagation. [[PUB](https://doi.org/10.1016/j.media.2015.09.005)] [**`pc.`**]
- Non Local Spatial and Angular Matching: Enabling higher spatial resolution diffusion MRI datasets through adaptive denoising. [[PUB](https://doi.org/10.1016/j.media.2016.02.010)]
- PCA-based groupwise image registration for quantitative MRI. [[PUB](https://doi.org/10.1016/j.media.2015.12.004)] [**`medi.`**]
- Real-time pose estimation of devices from x-ray images: Application to x-ray/echo registration for cardiac interventions. [[PUB](https://doi.org/10.1016/j.media.2016.04.008)]
- Registration of dynamic multiview 2D ultrasound and late gadolinium enhanced images of the heart: Application to hypertrophic cardiomyopathy characterization. [[PUB](https://doi.org/10.1016/j.media.2015.10.010)] [**`medi.`**]

### MICCAI
- 2D-3D Registration Accuracy Estimation for Optimised Planning of Image-Guided Pancreatobiliary Interventions. [[PUB](https://doi.org/10.1007/978-3-319-46720-7_60)]
- A Deep Metric for Multimodal Registration. [[PUB](https://doi.org/10.1007/978-3-319-46726-9_2)]
- Accuracy Estimation for Medical Image Registration Using Regression Forests. [[PUB](https://doi.org/10.1007/978-3-319-46726-9_13)] [**`medi.`**]
- Anatomically Constrained Video-CT Registration via the V-IMLOP Algorithm. [[PUB](https://doi.org/10.1007/978-3-319-46726-9_16)] [**`medi.`**]
- Bilateral Weighted Adaptive Local Similarity Measure for Registration in Neurosurgery. [[PUB](https://doi.org/10.1007/978-3-319-46726-9_10)] [**`medi.`**]
- Deformable 3D-2D Registration of Known Components for Image Guidance in Spine Surgery. [[PUB](https://doi.org/10.1007/978-3-319-46726-9_15)] [**`medi.`**]
- Diffeomorphic Density Registration in Thoracic Computed Tomography. [[PUB](https://doi.org/10.1007/978-3-319-46726-9_6)] [**`medi.`**]
- GPNLPerf: Robust 4d Non-rigid Motion Correction for Myocardial Perfusion Analysis. [[PUB](https://doi.org/10.1007/978-3-319-46726-9_30)] [**`medi.`**]
- Inertial Demons: A Momentum-Based Diffeomorphic Registration Framework. [[PUB](https://doi.org/10.1007/978-3-319-46726-9_5)]
- Learning Optimization Updates for Multimodal Registration. [[PUB](https://doi.org/10.1007/978-3-319-46726-9_3)]
- Learning-Based Multimodal Image Registration for Prostate Cancer Radiation Therapy. [[PUB](https://doi.org/10.1007/978-3-319-46726-9_1)]
- Motion-Robust Reconstruction Based on Simultaneous Multi-slice Registration for Diffusion-Weighted MRI of Moving Subjects. [[PUB](https://doi.org/10.1007/978-3-319-46726-9_63)] [**`medi.`**]
- Registration-Free Simultaneous Catheter and Environment Modelling. [[PUB](https://doi.org/10.1007/978-3-319-46720-7_61)] [**`medi.`**]
- Temporal Registration in In-Utero Volumetric MRI Time Series. [[PUB](https://doi.org/10.1007/978-3-319-46726-9_7)] [**`medi.`**]
- Towards Automated Ultrasound Transesophageal Echocardiography and X-Ray Fluoroscopy Fusion Using an Image-Based Co-registration Method. [[PUB](https://doi.org/10.1007/978-3-319-46720-7_46)] [**`medi.`**]
- Vascular Registration in Photoacoustic Imaging by Low-Rank Alignment via Foreground, Background and Complement Decomposition. [[PUB](https://doi.org/10.1007/978-3-319-46726-9_38)] [**`medi.`**]

### JBHI
- Registration of Pre- and Postresection Ultrasound Volumes With Noncorresponding Regions in Neurosurgery. [[PUB](https://doi.org/10.1109/JBHI.2016.2554122)]
- Stitching and Surface Reconstruction From Endoscopic Image Sequences: A Review of Applications and Methods. [[PUB](https://doi.org/10.1109/JBHI.2014.2384134)]
- Synchronization and Registration of Cine Magnetic Resonance and Dynamic Computed Tomography Images of the Heart. [[PUB](https://doi.org/10.1109/JBHI.2015.2453639)]
- α-Information-Based Registration of Dynamic Scans for Magnetic Resonance Cystography. [[PUB](https://doi.org/10.1109/JBHI.2015.2441744)] [**`medi.`**]

### MM
- LSOD: Local Sparse Orthogonal Descriptor for Image Matching. [[PUB](https://doi.org/10.1145/2964284.2967217)]
- MatchDR: Image Correspondence by Leveraging Distance Ratio Constraint. [[PUB](https://doi.org/10.1145/2964284.2967293)]

### CCS
- PREDATOR: Proactive Recognition and Elimination of Domain Abuse at Time-Of-Registration. [[PUB](https://doi.org/10.1145/2976749.2978317)]

### JMLR
- Stereo Matching by Training a Convolutional Neural Network to Compare Image Patches. [[PUB](https://jmlr.org/papers/v17/15-535.html)]

### S&P
- Domain-Z: 28 Registrations Later Measuring the Exploitation of Residual Trust in Domains. [[PUB](https://doi.org/10.1109/SP.2016.47)]

## 2015

### CVPR
- A low-dimensional step pattern analysis algorithm with application to multimodal retinal image registration. [[PUB](https://doi.org/10.1109/CVPR.2015.7298707)]
- Adaptive as-natural-as-possible image stitching. [[PUB](https://doi.org/10.1109/CVPR.2015.7298719)] [**`oth.`**]
- BOLD - Binary online learned descriptor for efficient image matching. [[PUB](https://doi.org/10.1109/CVPR.2015.7298850)]
- Deep correlation for matching images and text. [[PUB](https://doi.org/10.1109/CVPR.2015.7298966)]
- Deep sparse representation for robust image registration. [[PUB](https://doi.org/10.1109/CVPR.2015.7299123)] [**`medi.`**]
- Dense, accurate optical flow estimation with piecewise parametric model. [[PUB](https://doi.org/10.1109/CVPR.2015.7298704)] [**`oth.`**]
- Efficient sparse-to-dense optical flow estimation using a learned basis and layers. [[PUB](https://doi.org/10.1109/CVPR.2015.7298607)]
- Enriching object detection with 2D-3D registration and continuous viewpoint estimation. [[PUB](https://doi.org/10.1109/CVPR.2015.7298866)]
- EpicFlow: Edge-preserving interpolation of correspondences for optical flow. [[PUB](https://doi.org/10.1109/CVPR.2015.7298720)] [**`oth.`**]
- Hierarchically-constrained optical flow. [[PUB](https://doi.org/10.1109/CVPR.2015.7298955)]
- Large-scale and drift-free surface reconstruction using online subvolume registration. [[PUB](https://doi.org/10.1109/CVPR.2015.7299077)] [**`pc.`**]
- LMI-based 2D-3D registration: From uncalibrated images to Euclidean scene. [[PUB](https://doi.org/10.1109/CVPR.2015.7299079)]
- Matching bags of regions in RGBD images. [[PUB](https://doi.org/10.1109/CVPR.2015.7298957)]
- Non-rigid registration of images with geometric and photometric deformation by using local affine Fourier-moment matching. [[PUB](https://doi.org/10.1109/CVPR.2015.7298905)] [**`medi.`**]
- Robust image alignment with multiple feature descriptors and matching-guided neighborhoods. [[PUB](https://doi.org/10.1109/CVPR.2015.7298802)]
- The stitched puppet: A graphical model of 3D human shape and pose. [[PUB](https://doi.org/10.1109/CVPR.2015.7298976)]

### ICCV
- An Adaptive Data Representation for Robust Point-Set Registration and Merging. [[PUB](https://doi.org/10.1109/ICCV.2015.488)] [**`pc.`**]
- Beyond Gauss: Image-Set Matching on the Riemannian Manifold of PDFs. [[PUB](https://doi.org/10.1109/ICCV.2015.468)]
- Dense Image Registration and Deformable Surface Reconstruction in Presence of Occlusions and Minimal Texture. [[PUB](https://doi.org/10.1109/ICCV.2015.262)]
- Dense Optical Flow Prediction from a Static Image. [[PUB](https://doi.org/10.1109/ICCV.2015.281)]
- FlowNet: Learning Optical Flow with Convolutional Networks. [[PUB](https://doi.org/10.1109/ICCV.2015.316)]
- Globally Optimal 2D-3D Registration from Points or Lines without Correspondences. [[PUB](https://doi.org/10.1109/ICCV.2015.244)] [**`pc.`**]
- Learning Parametric Distributions for Image Super-Resolution: Where Patch Matching Meets Sparse Coding. [[PUB](https://doi.org/10.1109/ICCV.2015.59)] [**`dep.`**]
- Multi-image Matching via Fast Alternating Minimization. [[PUB](https://doi.org/10.1109/ICCV.2015.459)] [**`oth.`**]
- Multimodal Convolutional Neural Networks for Matching Image and Sentence. [[PUB](https://doi.org/10.1109/ICCV.2015.301)] [**`dep.`**]
- On Statistical Analysis of Neuroimages with Imperfect Registration. [[PUB](https://doi.org/10.1109/ICCV.2015.83)]
- Rendering of Eyes for Eye-Shape Registration and Gaze Estimation. [[PUB](https://doi.org/10.1109/ICCV.2015.428)] [**`data.`**]
- Robust and Optimal Sum-of-Squares-Based Point-to-Plane Registration of Image Sets and Structured Scenes. [[PUB](https://doi.org/10.1109/ICCV.2015.237)]
- Robust Nonrigid Registration by Convex Optimization. [[PUB](https://doi.org/10.1109/ICCV.2015.236)]

### AAAI
- Multi-View Point Registration via Alternating Optimization. [[PUB](https://doi.org/10.1609/aaai.v29i1.9791)]

### IJCAI
- Groupwise Registration of Aerial Images. [[PUB](http://ijcai.org/Abstract/15/302)] [**`rs.`**]

### TPAMI
- Automatic Analysis of Facial Affect: A Survey of Registration, Representation, and Recognition. [[PUB](https://doi.org/10.1109/TPAMI.2014.2366127)] [**`data.`**]
- Non-Rigid Graph Registration Using Active Testing Search. [[PUB](https://doi.org/10.1109/TPAMI.2014.2343235)]
- Why Does Mutual-Information Work for Image Registration? A Deterministic Explanation. [[PUB](https://doi.org/10.1109/TPAMI.2014.2361512)]

### IJCV
- A 3D Scene Registration Method via Covariance Descriptors and an Evolutionary Stable Strategy Game Theory Solver - Fusing Photometric and Shape-Based Features. [[PUB](https://doi.org/10.1007/s11263-015-0820-2)]
- An Elastic Deformation Field Model for Object Detection and Tracking. [[PUB](https://doi.org/10.1007/s11263-014-0736-2)] [**`oth.`**]
- Shape Description and Matching Using Integral Invariants on Eccentricity Transformed Images. [[PUB](https://doi.org/10.1007/s11263-014-0773-x)]
- Towards 3D Face Recognition in the Real: A Registration-Free Approach Using Fine-Grained Matching of 3D Keypoint Descriptors. [[PUB](https://doi.org/10.1007/s11263-014-0785-6)]

### TMI
- 1D-3D Registration for Intra-Operative Nuclear Imaging in Radio-Guided Surgery. [[PUB](https://doi.org/10.1109/TMI.2014.2363551)]
- Automatic Deformable MR-Ultrasound Registration for Image-Guided Neurosurgery. [[PUB](https://doi.org/10.1109/TMI.2014.2354352)]
- Biomechanically Constrained Surface Registration: Application to MR-TRUS Fusion for Prostate Interventions. [[PUB](https://doi.org/10.1109/TMI.2015.2440253)]
- Fluorescence Lifetime Imaging and Intravascular Ultrasound: Co-Registration Study Using Ex Vivo Human Coronaries. [[PUB](https://doi.org/10.1109/TMI.2014.2350491)] [**`medi.`**]
- Low-Dimensional Non-Rigid Image Registration Using Statistical Deformation Models From Semi-Supervised Training Data. [[PUB](https://doi.org/10.1109/TMI.2015.2404572)]
- Simultaneous Registration of Location and Orientation in Intravascular Ultrasound Pullbacks Pairs Via 3D Graph-Based Optimization. [[PUB](https://doi.org/10.1109/TMI.2015.2444815)] [**`medi.`**]
- Statistical Biomechanical Surface Registration: Application to MR-TRUS Fusion for Prostate Interventions. [[PUB](https://doi.org/10.1109/TMI.2015.2443978)]
- Three-Dimensional Nonrigid MR-TRUS Registration Using Dual Optimization. [[PUB](https://doi.org/10.1109/TMI.2014.2375207)] [**`medi.`**]
- Validation of a Nonrigid Registration Error Detection Algorithm Using Clinical MRI Brain Data. [[PUB](https://doi.org/10.1109/TMI.2014.2344911)] [**`medi.`**]

### MIA
- A Markov random field approach to group-wise registration/mosaicing with application to ultrasound. [[PUB](https://doi.org/10.1016/j.media.2015.05.011)] [**`medi.`**]
- Construction of 4D high-definition cortical surface atlases of infants: Methods and applications. [[PUB](https://doi.org/10.1016/j.media.2015.04.005)]
- Elastic registration of prostate MR images based on estimation of deformation states. [[PUB](https://doi.org/10.1016/j.media.2014.12.007)]
- Fast and robust 3D ultrasound registration - Block and game theoretic matching. [[PUB](https://doi.org/10.1016/j.media.2014.11.004)] [**`medi.`**]
- Fully automated 2D-3D registration and verification. [[PUB](https://doi.org/10.1016/j.media.2015.08.005)] [**`pc.`**]
- Interventional digital tomosynthesis from a standard fluoroscopy system using 2D-3D registration. [[PUB](https://doi.org/10.1016/j.media.2014.10.001)]
- Landmark constrained genus-one surface Teichmüller map applied to surface registration in medical imaging. [[PUB](https://doi.org/10.1016/j.media.2015.04.006)]
- Multiscale properties of weighted total variation flow with applications to denoising and registration. [[PUB](https://doi.org/10.1016/j.media.2015.04.013)]
- Non-rigid multi-frame registration of cell nuclei in live cell fluorescence microscopy image data. [[PUB](https://doi.org/10.1016/j.media.2014.07.006)] [**`medi.`**]
- Patient-specific biomechanical model as whole-body CT image registration tool. [[PUB](https://doi.org/10.1016/j.media.2014.12.008)] [**`medi.`**]
- Population-based prediction of subject-specific prostate deformation for MR-to-ultrasound image registration. [[PUB](https://doi.org/10.1016/j.media.2015.10.006)] [**`medi.`**]
- Predict brain MR image registration via sparse learning of appearance and transformation. [[PUB](https://doi.org/10.1016/j.media.2014.10.007)]
- Probabilistic non-linear registration with spatially adaptive regularisation. [[PUB](https://doi.org/10.1016/j.media.2015.08.006)]
- Quantification of local changes in myocardial motion by diffeomorphic registration via currents: Application to paced hypertrophic obstructive cardiomyopathy in 2D echocardiographic sequences. [[PUB](https://doi.org/10.1016/j.media.2014.10.005)]
- Robust inverse-consistent affine CT-MR registration in MRI-assisted and MRI-alone prostate radiation therapy. [[PUB](https://doi.org/10.1016/j.media.2015.04.014)] [**`medi.`**]
- Skuller: A volumetric shape registration algorithm for modeling skull deformities. [[PUB](https://doi.org/10.1016/j.media.2015.03.005)] [**`medi.`**]

### MICCAI
- A 2D-3D Registration Framework for Freehand TRUS-Guided Prostate Biopsy. [[PUB](https://doi.org/10.1007/978-3-319-24571-3_33)]
- A Registration Approach to Endoscopic Laser Speckle Contrast Imaging for Intrauterine Visualisation of Placental Vessels. [[PUB](https://doi.org/10.1007/978-3-319-24553-9_56)] [**`medi.`**]
- A Robust Outlier Elimination Approach for Multimodal Retina Image Registration. [[PUB](https://doi.org/10.1007/978-3-319-24571-3_40)] [**`medi.`**]
- A Stochastic Quasi-Newton Method for Non-Rigid Image Registration. [[PUB](https://doi.org/10.1007/978-3-319-24571-3_36)] [**`medi.`**]
- Combining Transversal and Longitudinal Registration in IVUS Studies. [[PUB](https://doi.org/10.1007/978-3-319-24571-3_42)] [**`medi.`**]
- Crossing-Lines Registration for Direct Electromagnetic Navigation. [[PUB](https://doi.org/10.1007/978-3-319-24571-3_39)] [**`medi.`**]
- Dictionary Learning Based Image Descriptor for Myocardial Registration of CP-BOLD MR. [[PUB](https://doi.org/10.1007/978-3-319-24571-3_25)] [**`medi.`**]
- Estimating Patient Specific Templates for Pre-operative and Follow-Up Brain Tumor Registration. [[PUB](https://doi.org/10.1007/978-3-319-24571-3_27)] [**`medi.`**]
- Flexible Reconstruction and Correction of Unpredictable Motion from Stacks of 2D Images. [[PUB](https://doi.org/10.1007/978-3-319-24571-3_66)] [**`medi.`**]
- Image Based Surgical Instrument Pose Estimation with Multi-class Labelling and Optical Flow. [[PUB](https://doi.org/10.1007/978-3-319-24553-9_41)]
- Locally Orderless Registration for Diffusion Weighted Images. [[PUB](https://doi.org/10.1007/978-3-319-24571-3_37)] [**`medi.`**]
- Mid-Space-Independent Symmetric Data Term for Pairwise Deformable Image Registration. [[PUB](https://doi.org/10.1007/978-3-319-24571-3_32)] [**`medi.`**]
- Motion Compensated Abdominal Diffusion Weighted MRI by Simultaneous Image Registration and Model Estimation (SIR-ME). [[PUB](https://doi.org/10.1007/978-3-319-24574-4_60)] [**`medi.`**]
- Registration of Color and OCT Fundus Images Using Low-dimensional Step Pattern Analysis. [[PUB](https://doi.org/10.1007/978-3-319-24571-3_26)] [**`medi.`**]
- Robust PET Motion Correction Using Non-local Spatio-temporal Priors. [[PUB](https://doi.org/10.1007/978-3-319-24571-3_77)] [**`medi.`**]
- Scale Factor Point Spread Function Matching: Beyond Aliasing in Image Resampling. [[PUB](https://doi.org/10.1007/978-3-319-24571-3_81)]
- Simultaneous Denoising and Registration for Accurate Cardiac Diffusion Tensor Reconstruction from MRI. [[PUB](https://doi.org/10.1007/978-3-319-24553-9_27)] [**`medi.`**]
- Space-Frequency Detail-Preserving Construction of Neonatal Brain Atlases. [[PUB](https://doi.org/10.1007/978-3-319-24571-3_31)] [**`medi.`**]
- Structured Decision Forests for Multi-modal Ultrasound Image Registration. [[PUB](https://doi.org/10.1007/978-3-319-24571-3_44)] [**`medi.`**]
- Topography-Based Registration of Developing Cortical Surfaces in Infants Using Multidirectional Varifold Representation. [[PUB](https://doi.org/10.1007/978-3-319-24571-3_28)]
- Which Metrics Should Be Used in Non-linear Registration Evaluation?. [[PUB](https://doi.org/10.1007/978-3-319-24571-3_47)] [**`medi.`**]

### IPMI
- Construction of An Unbiased Spatio-Temporal Atlas of the Tongue During Speech. [[PUB](https://doi.org/10.1007/978-3-319-19992-4_57)] [**`medi.`**]
- Finite-Dimensional Lie Algebras for Fast Diffeomorphic Image Registration. [[PUB](https://doi.org/10.1007/978-3-319-19992-4_19)] [**`medi.`**]
- Joint Segmentation and Registration Through the Duality of Congealing and Maximum Likelihood Estimate. [[PUB](https://doi.org/10.1007/978-3-319-19992-4_27)] [**`medi.`**]
- Segmenting the Brain Surface from CT Images with Artifacts Using Dictionary Learning for Non-rigid MR-CT Registration. [[PUB](https://doi.org/10.1007/978-3-319-19992-4_52)]
- Self-Aligning Manifolds for Matching Disparate Medical Image Datasets. [[PUB](https://doi.org/10.1007/978-3-319-19992-4_28)] [**`medi.`**]
- Simultaneous Longitudinal Registration with Group-Wise Similarity Prior. [[PUB](https://doi.org/10.1007/978-3-319-19992-4_59)]

### MM
- SkyStitch: A Cooperative Multi-UAV-based Real-time Video Surveillance System with Stitching. [[PUB](https://doi.org/10.1145/2733373.2806225)]

## 2014

### CVPR
- Deformable Registration of Feature-Endowed Point Sets Based on Tensor Fields. [[PUB](https://doi.org/10.1109/CVPR.2014.355)]
- Discriminative Feature-to-Point Matching in Image-Based Localization. [[PUB](https://doi.org/10.1109/CVPR.2014.73)] [**`pc.`**]
- Evaluation of Scan-Line Optimization for 3D Medical Image Registration. [[PUB](https://doi.org/10.1109/CVPR.2014.393)]
- Fast and Accurate Image Matching with Cascade Hashing for 3D Reconstruction. [[PUB](https://doi.org/10.1109/CVPR.2014.8)]
- Fast Edge-Preserving PatchMatch for Large Displacement Optical Flow. [[PUB](https://doi.org/10.1109/CVPR.2014.452)] [**`oth.`**]
- FAUST: Dataset and Evaluation for 3D Mesh Registration. [[PUB](https://doi.org/10.1109/CVPR.2014.491)]
- Parallax-Tolerant Image Stitching. [[PUB](https://doi.org/10.1109/CVPR.2014.423)] [**`oth.`**]
- Shape-Preserving Half-Projective Warps for Image Stitching. [[PUB](https://doi.org/10.1109/CVPR.2014.422)]
- SteadyFlow: Spatially Smooth Optical Flow for Video Stabilization. [[PUB](https://doi.org/10.1109/CVPR.2014.536)] [**`oth.`**]
- Surface Registration by Optimization in Constrained Diffeomorphism Space. [[PUB](https://doi.org/10.1109/CVPR.2014.531)] [**`pc.`**]
- Using a Deformation Field Model for Localizing Faces and Facial Points under Weak Supervision. [[PUB](https://doi.org/10.1109/CVPR.2014.472)] [**`oth.`**]

### ECCV
- A Generative Model for the Joint Registration of Multiple Point Sets. [[PUB](https://doi.org/10.1007/978-3-319-10584-0_8)] [**`pc.`**]
- Highly Overparameterized Optical Flow Using PatchMatch Belief Propagation. [[PUB](https://doi.org/10.1007/978-3-319-10578-9_15)] [**`oth.`**]
- Learning Brightness Transfer Functions for the Joint Recovery of Illumination Changes and Optical Flow. [[PUB](https://doi.org/10.1007/978-3-319-10590-1_30)] [**`oth.`**]
- Local Estimation of High Velocity Optical Flow with Correlation Image Sensor. [[PUB](https://doi.org/10.1007/978-3-319-10578-9_16)] [**`oth.`**]
- Metric-Based Pairwise and Multiple Image Registration. [[PUB](https://doi.org/10.1007/978-3-319-10605-2_16)]
- Multi-modal and Multi-spectral Registration for Natural Images. [[PUB](https://doi.org/10.1007/978-3-319-10593-2_21)] [**`nat.`**]
- Non-local Total Generalized Variation for Optical Flow Estimation. [[PUB](https://doi.org/10.1007/978-3-319-10590-1_29)] [**`oth.`**]
- Nonrigid Surface Registration and Completion from RGBD Images. [[PUB](https://doi.org/10.1007/978-3-319-10605-2_5)] [**`pc.`**]
- Optical Flow Estimation with Channel Constancy. [[PUB](https://doi.org/10.1007/978-3-319-10590-1_28)] [**`oth.`**]
- Spatiotemporal Background Subtraction Using Minimum Spanning Tree and Optical Flow. [[PUB](https://doi.org/10.1007/978-3-319-10584-0_34)] [**`oth.`**]
- Surface Matching and Registration by Landmark Curve-Driven Canonical Quasiconformal Mapping. [[PUB](https://doi.org/10.1007/978-3-319-10590-1_46)]
- Tractable and Reliable Registration of 2D Point Sets. [[PUB](https://doi.org/10.1007/978-3-319-10590-1_26)] [**`pc.`**]
- Video Registration to SfM Models. [[PUB](https://doi.org/10.1007/978-3-319-10602-1_1)]

### TPAMI
- A Markov Random Field Groupwise Registration Framework for Face Recognition. [[PUB](https://doi.org/10.1109/TPAMI.2013.141)] [**`medi.`**]
- A Unified Approach for Registration and Depth in Depth from Defocus. [[PUB](https://doi.org/10.1109/TPAMI.2014.14)]
- As-Projective-As-Possible Image Stitching with Moving DLT. [[PUB](https://doi.org/10.1109/TPAMI.2013.247)] [**`oth.`**]
- Image Geo-Localization Based on MultipleNearest Neighbor Feature Matching UsingGeneralized Graphs. [[PUB](https://doi.org/10.1109/TPAMI.2014.2299799)]

### IJCV
- A Quantitative Analysis of Current Practices in Optical Flow Estimation and the Principles Behind Them. [[PUB](https://doi.org/10.1007/s11263-013-0644-x)]
- Demisting the Hough Transform for 3D Shape Recognition and Registration. [[PUB](https://doi.org/10.1007/s11263-013-0623-2)]
- Hough Pyramid Matching: Speeded-Up Geometry Re-ranking for Large Scale Image Retrieval. [[PUB](https://doi.org/10.1007/s11263-013-0659-3)]
- Spectral Log-Demons: Diffeomorphic Image Registration with Very Large Deformations. [[PUB](https://doi.org/10.1007/s11263-013-0681-5)]
- Spline-Based Hybrid Image Registration using Landmark and Intensity Information based on Matrix-Valued Non-radial Basis Functions. [[PUB](https://doi.org/10.1007/s11263-013-0642-z)]

### TMI
- A Discriminative Structural Similarity Measure and its Application to Video-Volume Registration for Endoscope Three-Dimensional Motion Tracking. [[PUB](https://doi.org/10.1109/TMI.2014.2307052)] [**`medi.`**]
- A Mathematical Framework for the Registration and Analysis of Multi-Fascicle Models for Population Studies of the Brain Microstructure. [[PUB](https://doi.org/10.1109/TMI.2013.2289381)] [**`medi.`**]
- A Mechanics-Based Nonrigid Registration Method for Liver Surgery Using Sparse Intraoperative Data. [[PUB](https://doi.org/10.1109/TMI.2013.2283016)] [**`medi.`**]
- A New Fast Accurate Nonlinear Medical Image Registration Program Including Surface Preserving Regularization. [[PUB](https://doi.org/10.1109/TMI.2014.2332370)]
- A Nonlinear Biomechanical Model Based Registration Method for Aligning Prone and Supine MR Breast Images. [[PUB](https://doi.org/10.1109/TMI.2013.2294539)] [**`medi.`**]
- A Unified Approach to Diffusion Direction Sensitive Slice Registration and 3-D DTI Reconstruction From Moving Fetal Brain Anatomy. [[PUB](https://doi.org/10.1109/TMI.2013.2284014)]
- Accurate High-Resolution Measurements of 3-D Tissue Dynamics With Registration-Enhanced Displacement Encoded MRI. [[PUB](https://doi.org/10.1109/TMI.2014.2311755)]
- Application of Tolerance Limits to the Characterization of Image Registration Performance. [[PUB](https://doi.org/10.1109/TMI.2014.2317796)] [**`medi.`**]
- Comparative Evaluation of Registration Algorithms in Different Brain Databases With Varying Difficulty: Results and Insights. [[PUB](https://doi.org/10.1109/TMI.2014.2330355)] [**`medi.`**]
- Elastic Shape Analysis of Cylindrical Surfaces for 3D/2D Registration in Endometrial Tissue Characterization. [[PUB](https://doi.org/10.1109/TMI.2014.2300935)] [**`medi.`**]
- Fast Local Trust Region Technique for Diffusion Tensor Registration Using Exact Reorientation and Regularization. [[PUB](https://doi.org/10.1109/TMI.2013.2274051)]
- Fundus Image Mosaicking for Information Augmentation in Computer-Assisted Slit-Lamp Imaging. [[PUB](https://doi.org/10.1109/TMI.2014.2309440)]
- Local Metric Learning in 2D/3D Deformable Registration With Application in the Abdomen. [[PUB](https://doi.org/10.1109/TMI.2014.2319193)] [**`medi.`**]
- Local Phase Tensor Features for 3-D Ultrasound to Statistical Shape+Pose Spine Model Registration. [[PUB](https://doi.org/10.1109/TMI.2014.2332571)] [**`medi.`**]
- Lung Segmentation in Chest Radiographs Using Anatomical Atlases With Nonrigid Registration. [[PUB](https://doi.org/10.1109/TMI.2013.2290491)] [**`medi.`**]
- Maximum Likelihood Doppler Frequency Estimation Under Decorrelation Noise for Quantifying Flow in Optical Coherence Tomography. [[PUB](https://doi.org/10.1109/TMI.2014.2309986)] [**`medi.`**]
- Multimodal Registration and Data Fusion for Cardiac Resynchronization Therapy Optimization. [[PUB](https://doi.org/10.1109/TMI.2014.2311694)] [**`medi.`**]
- Nonrigid Registration of Ultrasound and MRI Using Contextual Conditioned Mutual Information. [[PUB](https://doi.org/10.1109/TMI.2013.2294630)]
- Nonrigid Registration of Volumetric Images Using Ranked Order Statistics. [[PUB](https://doi.org/10.1109/TMI.2013.2286192)] [**`medi.`**]
- Oriented Gaussian Mixture Models for Nonrigid 2D/3D Coronary Artery Registration. [[PUB](https://doi.org/10.1109/TMI.2014.2300117)]
- PORTR: Pre-Operative and Post-Recurrence Brain Tumor Registration. [[PUB](https://doi.org/10.1109/TMI.2013.2293478)] [**`medi.`**]
- Registration of Whole-Mount Histology and Volumetric Imaging of the Prostate Using Particle Filtering. [[PUB](https://doi.org/10.1109/TMI.2014.2319231)]
- Retrospective Rigid Motion Correction in k-Space for Segmented Radial MRI. [[PUB](https://doi.org/10.1109/TMI.2013.2268898)] [**`medi.`**]
- Surface-Constrained Nonrigid Registration for Dose Monitoring in Prostate Cancer Radiotherapy. [[PUB](https://doi.org/10.1109/TMI.2014.2314574)] [**`medi.`**]
- Unsupervised Segmentation, Clustering, and Groupwise Registration of Heterogeneous Populations of Brain MR Images. [[PUB](https://doi.org/10.1109/TMI.2013.2270114)] [**`medi.`**]

### MIA
- An implicit sliding-motion preserving regularisation via bilateral filtering for deformable image registration. [[PUB](https://doi.org/10.1016/j.media.2014.05.005)]
- Automatic ultrasound-MRI registration for neurosurgery using the 2D and 3D LC2 Metric. [[PUB](https://doi.org/10.1016/j.media.2014.04.008)] [**`medi.`**]
- Concurrent tumor segmentation and registration with uncertainty-based sparse non-uniform graphs. [[PUB](https://doi.org/10.1016/j.media.2014.02.006)] [**`medi.`**]
- Cortical surface shift estimation using stereovision and optical flow motion tracking via projection image registration. [[PUB](https://doi.org/10.1016/j.media.2014.07.001)] [**`oth.`**]
- DIRBoost-An algorithm for boosting deformable image registration: Application to lung CT intra-subject registration. [[PUB](https://doi.org/10.1016/j.media.2013.12.006)] [**`medi.`**]
- High-resolution dynamic MR imaging of the thorax for respiratory motion correction of PET using groupwise manifold alignment. [[PUB](https://doi.org/10.1016/j.media.2014.05.010)] [**`medi.`**]
- Landmark matching based retinal image alignment by enforcing sparsity in correspondence matrix. [[PUB](https://doi.org/10.1016/j.media.2013.09.009)] [**`medi.`**]
- Large deformation diffeomorphic registration of diffusion-weighted imaging data. [[PUB](https://doi.org/10.1016/j.media.2014.06.012)]
- MRI to X-ray mammography intensity-based registration with simultaneous optimisation of pose and biomechanical transformation parameters. [[PUB](https://doi.org/10.1016/j.media.2014.03.003)]
- Multi-modal registration for correlative microscopy using image analogies. [[PUB](https://doi.org/10.1016/j.media.2013.12.005)] [**`medi.`**]
- Organ-focused mutual information for nonrigid multimodal registration of liver CT and Gd-EOB-DTPA-enhanced MRI. [[PUB](https://doi.org/10.1016/j.media.2013.09.002)]
- Pose-independent surface matching for intra-operative soft-tissue marker-less registration. [[PUB](https://doi.org/10.1016/j.media.2014.06.002)] [**`medi.`**]
- Respiratory motion correction in dynamic MRI using robust data decomposition registration - Application to DCE-MRI. [[PUB](https://doi.org/10.1016/j.media.2013.10.016)] [**`medi.`**]
- Self-similarity weighted mutual information: A new nonrigid image registration metric. [[PUB](https://doi.org/10.1016/j.media.2013.12.003)] [**`medi.`**]
- Statistical atlas construction via weighted functional boxplots. [[PUB](https://doi.org/10.1016/j.media.2014.03.001)] [**`medi.`**]
- Tumor sensitive matching flow: A variational method to detecting and segmenting perihepatic and perisplenic ovarian cancer metastases on contrast-enhanced abdominal CT. [[PUB](https://doi.org/10.1016/j.media.2014.04.001)]

### MICCAI
- 2D/3D Registration of TEE Probe from Two Non-orthogonal C-Arm Directions. [[PUB](https://doi.org/10.1007/978-3-319-10404-1_36)]
- Bayesian Principal Geodesic Analysis in Diffeomorphic Image Registration. [[PUB](https://doi.org/10.1007/978-3-319-10443-0_16)] [**`medi.`**]
- Combining Generative Models for Multifocal Glioma Segmentation and Registration. [[PUB](https://doi.org/10.1007/978-3-319-10404-1_95)] [**`medi.`**]
- Construction of a Coronary Artery Atlas from CT Angiography. [[PUB](https://doi.org/10.1007/978-3-319-10470-6_64)] [**`medi.`**]
- Construction of a Deformable Spatiotemporal MRI Atlas of the Fetal Brain: Evaluation of Similarity Metrics and Deformation Models. [[PUB](https://doi.org/10.1007/978-3-319-10470-6_37)] [**`medi.`**]
- Detection and Registration of Ribs in MRI Using Geometric and Appearance Models. [[PUB](https://doi.org/10.1007/978-3-319-10404-1_88)] [**`medi.`**]
- DR-BUDDI: Diffeomorphic Registration for Blip Up-Down Diffusion Imaging. [[PUB](https://doi.org/10.1007/978-3-319-10404-1_28)] [**`medi.`**]
- Erratum: Iterative Most Likely Oriented Point Registration. [[PUB](https://doi.org/10.1007/978-3-319-10404-1_101)] [**`medi.`**]
- Free-Form Deformation Using Lower-Order B-spline for Nonrigid Image Registration. [[PUB](https://doi.org/10.1007/978-3-319-10404-1_25)] [**`medi.`**]
- Gaussian Process Interpolation for Uncertainty Estimation in Image Registration. [[PUB](https://doi.org/10.1007/978-3-319-10404-1_34)] [**`medi.`**]
- Genus-One Surface Registration via Teichmüller Extremal Mapping. [[PUB](https://doi.org/10.1007/978-3-319-10443-0_4)]
- Geometric-Feature-Based Spectral Graph Matching in Pharyngeal Surface Registration. [[PUB](https://doi.org/10.1007/978-3-319-10404-1_33)]
- Hough Space Parametrization: Ensuring Global Consistency in Intensity-Based Registration. [[PUB](https://doi.org/10.1007/978-3-319-10404-1_35)] [**`medi.`**]
- Iterative Most Likely Oriented Point Registration. [[PUB](https://doi.org/10.1007/978-3-319-10404-1_23)] [**`medi.`**]
- Joint Parametric Reconstruction and Motion Correction Framework for Dynamic PET Data. [[PUB](https://doi.org/10.1007/978-3-319-10404-1_15)] [**`medi.`**]
- Label Inference with Registration and Patch Priors. [[PUB](https://doi.org/10.1007/978-3-319-10404-1_91)] [**`medi.`**]
- Motion Artefact Correction in Retinal Optical Coherence Tomography Using Local Symmetry. [[PUB](https://doi.org/10.1007/978-3-319-10470-6_17)] [**`medi.`**]
- Multispectral Image Registration Based on Local Canonical Correlation Analysis. [[PUB](https://doi.org/10.1007/978-3-319-10404-1_26)]
- Reduced-Dose Patient to Baseline CT Rigid Registration in 3D Radon Space. [[PUB](https://doi.org/10.1007/978-3-319-10404-1_37)] [**`medi.`**]
- Robust Anatomical Landmark Detection for MR Brain Image Registration. [[PUB](https://doi.org/10.1007/978-3-319-10404-1_24)]
- Robust Registration of Longitudinal Spine CT. [[PUB](https://doi.org/10.1007/978-3-319-10404-1_32)] [**`medi.`**]
- Sparse Bayesian Registration. [[PUB](https://doi.org/10.1007/978-3-319-10404-1_30)] [**`medi.`**]
- Spatially Varying Registration Using Gaussian Processes. [[PUB](https://doi.org/10.1007/978-3-319-10470-6_52)] [**`medi.`**]
- Spatially-Varying Metric Learning for Diffeomorphic Image Registration: A Variational Framework. [[PUB](https://doi.org/10.1007/978-3-319-10404-1_29)] [**`medi.`**]
- Speckle Reduction in Optical Coherence Tomography by Image Registration and Matrix Completion. [[PUB](https://doi.org/10.1007/978-3-319-10404-1_21)] [**`medi.`**]
- Topology Preservation and Anatomical Feasibility in Random Walker Image Registration. [[PUB](https://doi.org/10.1007/978-3-319-10404-1_27)] [**`medi.`**]

### JBHI
- A Spatiotemporal-Based Scheme for Efficient Registration-Based Segmentation of Thoracic 4-D MRI. [[PUB](https://doi.org/10.1109/JBHI.2013.2282183)]
- Efficient Acceleration of Mutual Information Computation for Nonrigid Registration Using CUDA. [[PUB](https://doi.org/10.1109/JBHI.2014.2310745)]
- Red Blood Cell Tracking Using Optical Flow Methods. [[PUB](https://doi.org/10.1109/JBHI.2013.2281915)]

### MM
- Efficient Cross-Domain Image Retrieval by Multi-Level Matching and Spatial Verification for Structural Similarity. [[PUB](https://doi.org/10.1145/2647868.2655032)] [**`nat.`**]
- Real-Time HDR Panorama Video. [[PUB](https://doi.org/10.1145/2647868.2655049)] [**`oth.`**]

### TPDS
- Task-Tree Based Large-Scale Mosaicking for Massive Remote Sensed Imageries with Dynamic DAG Scheduling. [[PUB](https://doi.org/10.1109/TPDS.2013.272)] [**`oth.`**]

### WWW
- XXXtortion?: inferring registration intent in the .XXX TLD. [[PUB](https://doi.org/10.1145/2566486.2567995)] [**`data.`**]

## 2013

### CVPR
- A Linear Approach to Matching Cuboids in RGBD Images. [[PUB](https://doi.org/10.1109/CVPR.2013.282)] [**`pc.`**]
- A Thousand Frames in Just a Few Words: Lingual Description of Videos through Latent Topics and Sparse Object Stitching. [[PUB](https://doi.org/10.1109/CVPR.2013.340)] [**`oth.`**]
- Accurate and Robust Registration of Nonrigid Surface Using Hierarchical Statistical Shape Model. [[PUB](https://doi.org/10.1109/CVPR.2013.383)] [**`medi.`**]
- Correspondence-Less Non-rigid Registration of Triangular Surface Meshes. [[PUB](https://doi.org/10.1109/CVPR.2013.295)]
- Groupwise Registration via Graph Shrinkage on the Image Manifold. [[PUB](https://doi.org/10.1109/CVPR.2013.301)] [**`data.`**]
- Hyperbolic Harmonic Mapping for Constrained Brain Surface Registration. [[PUB](https://doi.org/10.1109/CVPR.2013.327)]
- Joint Spectral Correspondence for Disparate Image Matching. [[PUB](https://doi.org/10.1109/CVPR.2013.361)]
- Large Displacement Optical Flow from Nearest Neighbor Fields. [[PUB](https://doi.org/10.1109/CVPR.2013.316)]
- Learning Class-to-Image Distance with Object Matchings. [[PUB](https://doi.org/10.1109/CVPR.2013.108)]
- Optical Flow Estimation Using Laplacian Mesh Energy. [[PUB](https://doi.org/10.1109/CVPR.2013.315)]
- Robust Estimation of Nonrigid Transformation for Point Set Registration. [[PUB](https://doi.org/10.1109/CVPR.2013.279)] [**`pc.`**]

### ICCV
- A General Dense Image Matching Framework Combining Direct and Feature-Based Costs. [[PUB](https://doi.org/10.1109/ICCV.2013.30)]
- A Generic Deformation Model for Dense Non-rigid Surface Registration: A Higher-Order MRF-Based Approach. [[PUB](https://doi.org/10.1109/ICCV.2013.417)] [**`pc.`**]
- A Global Linear Method for Camera Pose Registration. [[PUB](https://doi.org/10.1109/ICCV.2013.66)]
- A Novel Earth Mover&apos;s Distance Methodology for Image Matching with Gaussian Mixture Models. [[PUB](https://doi.org/10.1109/ICCV.2013.212)]
- A Unified Rolling Shutter and Motion Blur Model for 3D Visual Registration. [[PUB](https://doi.org/10.1109/ICCV.2013.252)] [**`pc.`**]
- Automatic Registration of RGB-D Scans via Salient Directions. [[PUB](https://doi.org/10.1109/ICCV.2013.349)]
- Coherent Motion Segmentation in Moving Camera Videos Using Optical Flow Orientations. [[PUB](https://doi.org/10.1109/ICCV.2013.199)] [**`oth.`**]
- DCSH - Matching Patches in RGBD Images. [[PUB](https://doi.org/10.1109/ICCV.2013.18)] [**`nat.`**]
- DeepFlow: Large Displacement Optical Flow with Deep Matching. [[PUB](https://doi.org/10.1109/ICCV.2013.175)]
- Geometric Registration Based on Distortion Estimation. [[PUB](https://doi.org/10.1109/ICCV.2013.327)] [**`pc.`**]
- Go-ICP: Solving 3D Registration Efficiently and Globally Optimally. [[PUB](https://doi.org/10.1109/ICCV.2013.184)] [**`pc.`**]
- Multiple Non-rigid Surface Detection and Registration. [[PUB](https://doi.org/10.1109/ICCV.2013.249)]
- Optical Flow via Locally Adaptive Fusion of Complementary Data Costs. [[PUB](https://doi.org/10.1109/ICCV.2013.415)]
- To Aggregate or Not to aggregate: Selective Match Kernels for Image Search. [[PUB](https://doi.org/10.1109/ICCV.2013.177)]
- Uncertainty-Driven Efficiently-Sampled Sparse Graphical Models for Concurrent Tumor Segmentation and Atlas Registration. [[PUB](https://doi.org/10.1109/ICCV.2013.85)] [**`medi.`**]

### IJCAI
- Accelerated Robust Point Cloud Registration in Natural Environments through Positive and Unlabeled Learning. [[PUB](http://www.aaai.org/ocs/index.php/IJCAI/IJCAI13/paper/view/6848)] [**`pc.`**]

### TPAMI
- Groupwise Elastic Registration by a New Sparsity-Promoting Metric: Application to the Alignment of Cardiac Magnetic Resonance Perfusion Images. [[PUB](https://doi.org/10.1109/TPAMI.2013.74)] [**`medi.`**]
- Iterative Closest Normal Point for 3D Face Recognition. [[PUB](https://doi.org/10.1109/TPAMI.2012.107)] [**`data.`**]
- Learning a Confidence Measure for Optical Flow. [[PUB](https://doi.org/10.1109/TPAMI.2012.171)]
- Locally Orderless Registration. [[PUB](https://doi.org/10.1109/TPAMI.2012.238)]
- Multiview Face Detection and Registration Requiring Minimal Manual Intervention. [[PUB](https://doi.org/10.1109/TPAMI.2013.37)] [**`medi.`**]
- Range Image Registration Using a Photometric Metric under Unknown Lighting. [[PUB](https://doi.org/10.1109/TPAMI.2013.21)] [**`pc.`**]
- Robust Simultaneous Registration and Segmentation with Sparse Error Reconstruction. [[PUB](https://doi.org/10.1109/TPAMI.2012.103)]
- Shape Representation and Registration in Vector Implicit Spaces: Adopting a Closed-Form Solution in the Optimization Process. [[PUB](https://doi.org/10.1109/TPAMI.2012.245)]
- Simultaneous Registration of Multiple Images: Similarity Metrics and Efficient Optimization. [[PUB](https://doi.org/10.1109/TPAMI.2012.196)] [**`medi.`**]
- Spectral 6DOF Registration of Noisy 3D Range Data with Partial Overlap. [[PUB](https://doi.org/10.1109/TPAMI.2012.173)] [**`data.`**]

### IJCV
- A Theory of Minimal 3D Point to 3D Plane Registration and Its Generalization. [[PUB](https://doi.org/10.1007/s11263-012-0576-x)]
- A Variational Approach to Video Registration with Subspace Constraints. [[PUB](https://doi.org/10.1007/s11263-012-0607-7)]
- Adaptive Non-rigid Registration and Structure from Motion from Image Trajectories. [[PUB](https://doi.org/10.1007/s11263-012-0577-9)]
- Fully Automatic Registration of Image Sets on Approximate Geometry. [[PUB](https://doi.org/10.1007/s11263-012-0552-5)]
- Geodesics, Parallel Transport &amp; One-Parameter Subgroups for Diffeomorphic Image Registration. [[PUB](https://doi.org/10.1007/s11263-012-0598-4)]
- Online Detection of Repeated Structures in Point Clouds of Urban Scenes for Compression and Registration. [[PUB](https://doi.org/10.1007/s11263-012-0575-y)] [**`pc.`**]

### TMI
- 3D-2D Registration of Cerebral Angiograms: A Method and Evaluation on Clinical Images. [[PUB](https://doi.org/10.1109/TMI.2013.2259844)] [**`medi.`**]
- A Fast and Accurate Feature-Matching Algorithm for Minimally-Invasive Endoscopic Images. [[PUB](https://doi.org/10.1109/TMI.2013.2239306)]
- A Locally Adaptive Regularization Based on Anisotropic Diffusion for Deformable Image Registration of Sliding Organs. [[PUB](https://doi.org/10.1109/TMI.2013.2274777)]
- A Piecewise Monotone Subgradient Algorithm for Accurate L1-TV Based Registration of Physical Slices With Discontinuities in Microscopy. [[PUB](https://doi.org/10.1109/TMI.2013.2242896)]
- A Probabilistic Patch-Based Label Fusion Model for Multi-Atlas Segmentation With Registration Refinement: Application to Cardiac MR Images. [[PUB](https://doi.org/10.1109/TMI.2013.2256922)] [**`medi.`**]
- Deformable Medical Image Registration: A Survey. [[PUB](https://doi.org/10.1109/TMI.2013.2265603)]
- Elastic Image Registration Versus Speckle Tracking for 2-D Myocardial Motion Estimation: A Direct Comparison In Vivo. [[PUB](https://doi.org/10.1109/TMI.2012.2230114)] [**`medi.`**]
- Ensemble Learning Incorporating Uncertain Registration. [[PUB](https://doi.org/10.1109/TMI.2012.2236651)]
- Evaluation of a System for High-Accuracy 3D Image-Based Registration of Endoscopic Video to C-Arm Cone-Beam CT for Image-Guided Skull Base Surgery. [[PUB](https://doi.org/10.1109/TMI.2013.2243464)] [**`medi.`**]
- Hybrid Feature-Based Diffeomorphic Registration for Tumor Tracking in 2-D Liver Ultrasound Images. [[PUB](https://doi.org/10.1109/tmi.2013.2262055)]
- Image-based Co-Registration of Angiography and Intravascular Ultrasound Images. [[PUB](https://doi.org/10.1109/TMI.2013.2279754)]
- Increasing the Automation of a 2D-3D Registration System. [[PUB](https://doi.org/10.1109/TMI.2012.2227337)]
- Interactive CT-Video Registration for the Continuous Guidance of Bronchoscopy. [[PUB](https://doi.org/10.1109/TMI.2013.2252361)]
- Intra-Operative 2-D Ultrasound and Dynamic 3-D Aortic Model Registration for Magnetic Navigation of Transcatheter Aortic Valve Implantation. [[PUB](https://doi.org/10.1109/TMI.2013.2275233)]
- List-Mode PET Motion Correction Using Markerless Head Tracking: Proof-of-Concept With Scans of Human Subject. [[PUB](https://doi.org/10.1109/TMI.2012.2219693)] [**`medi.`**]
- Longitudinal Image Registration With Temporally-Dependent Image Similarity Measure. [[PUB](https://doi.org/10.1109/TMI.2013.2269814)] [**`medi.`**]
- Model-Based Registration of Ex Vivo and In Vivo MRI of the Prostate Using Elastography. [[PUB](https://doi.org/10.1109/TMI.2013.2251469)] [**`medi.`**]
- MRF-Based Deformable Registration and Ventilation Estimation of Lung CT. [[PUB](https://doi.org/10.1109/TMI.2013.2246577)] [**`medi.`**]
- Multiple Atlas Construction From A Heterogeneous Brain MR Image Collection. [[PUB](https://doi.org/10.1109/TMI.2013.2239654)]
- Registration of 3D+t Coronary CTA and Monoplane 2D+t X-Ray Angiography. [[PUB](https://doi.org/10.1109/TMI.2013.2245421)] [**`medi.`**]
- Registration-Based Reconstruction of Four-Dimensional Cone Beam Computed Tomography. [[PUB](https://doi.org/10.1109/TMI.2013.2272882)]
- Structure Propagation for Image Registration. [[PUB](https://doi.org/10.1109/tmi.2013.2263151)] [**`medi.`**]
- Uncertainty Driven Probabilistic Voxel Selection for Image Registration. [[PUB](https://doi.org/10.1109/TMI.2013.2264467)]

### MIA
- A method of 2D/3D registration of a statistical mouse atlas with a planar X-ray projection and an optical photo. [[PUB](https://doi.org/10.1016/j.media.2013.02.009)] [**`pc.`**]
- Automatic carotid artery distensibility measurements from CTA using nonrigid registration. [[PUB](https://doi.org/10.1016/j.media.2013.02.007)]
- Automatic multimodal 2D/3D breast image registration using biomechanical FEM models and intensity-based optimization. [[PUB](https://doi.org/10.1016/j.media.2012.10.003)] [**`medi.`**]
- Bayesian characterization of uncertainty in intra-subject non-rigid registration. [[PUB](https://doi.org/10.1016/j.media.2013.03.002)] [**`medi.`**]
- Endoluminal surface registration for CT colonography using haustral fold matching. [[PUB](https://doi.org/10.1016/j.media.2013.04.006)]
- Evaluation of a Kalman-based block matching method to assess the bi-dimensional motion of the carotid artery wall in B-mode ultrasound sequences. [[PUB](https://doi.org/10.1016/j.media.2013.03.006)] [**`medi.`**]
- Joint CT/CBCT deformable registration and CBCT enhancement for cancer radiotherapy. [[PUB](https://doi.org/10.1016/j.media.2013.01.005)] [**`medi.`**]
- Left ventricle segmentation in MRI via convex relaxed distribution matching. [[PUB](https://doi.org/10.1016/j.media.2013.05.002)] [**`medi.`**]
- Multiview diffeomorphic registration: Application to motion and strain estimation from 3D echocardiography. [[PUB](https://doi.org/10.1016/j.media.2013.01.002)]
- Piecewise-diffeomorphic image registration: Application to the motion estimation between 3D CT lung images with sliding conditions. [[PUB](https://doi.org/10.1016/j.media.2012.10.001)] [**`medi.`**]
- Registration of 3D fetal neurosonography and MRI. [[PUB](https://doi.org/10.1016/j.media.2013.07.004)] [**`medi.`**]
- Statistical coronary motion models for 2D + t/3D registration of X-ray coronary angiography and CTA. [[PUB](https://doi.org/10.1016/j.media.2013.03.003)] [**`pc.`**]
- The impact of registration accuracy on imaging validation study design: A novel statistical power calculation. [[PUB](https://doi.org/10.1016/j.media.2013.04.008)]

### MICCAI
- A Bayesian Approach for Spatially Adaptive Regularisation in Non-rigid Registration. [[PUB](https://doi.org/10.1007/978-3-642-40763-5_2)] [**`medi.`**]
- A Generalised Spatio-Temporal Registration Framework for Dynamic PET Data: Application to Neuroreceptor Imaging. [[PUB](https://doi.org/10.1007/978-3-642-40811-3_27)] [**`medi.`**]
- A Generative Model for OCT Retinal Layer Segmentation by Integrating Graph-Based Multi-surface Searching and Image Registration. [[PUB](https://doi.org/10.1007/978-3-642-40811-3_54)] [**`medi.`**]
- A Symmetric 4D Registration Algorithm for Respiratory Motion Modeling. [[PUB](https://doi.org/10.1007/978-3-642-40763-5_19)] [**`medi.`**]
- A Variational Formulation for Discrete Registration. [[PUB](https://doi.org/10.1007/978-3-642-40760-4_24)] [**`medi.`**]
- A Viterbi Approach to Topology Inference for Large Scale Endomicroscopy Video Mosaicing. [[PUB](https://doi.org/10.1007/978-3-642-40811-3_51)] [**`medi.`**]
- Atlas Construction for Dynamic (4D) PET Using Diffeomorphic Transformations. [[PUB](https://doi.org/10.1007/978-3-642-40763-5_5)] [**`medi.`**]
- Automatic Detection of Blue-White Veil by Discrete Colour Matching in Dermoscopy Images. [[PUB](https://doi.org/10.1007/978-3-642-40760-4_57)] [**`medi.`**]
- Biomechanically Driven Registration of Pre- to Intra-Operative 3D Images for Laparoscopic Surgery. [[PUB](https://doi.org/10.1007/978-3-642-40763-5_1)] [**`medi.`**]
- Complex Lung Motion Estimation via Adaptive Bilateral Filtering of the Deformation Field. [[PUB](https://doi.org/10.1007/978-3-642-40760-4_4)]
- Configurable Automatic Detection and Registration of Fiducial Frames for Device-to-Image Registration in MRI-Guided Prostate Interventions. [[PUB](https://doi.org/10.1007/978-3-642-40760-4_45)] [**`medi.`**]
- Efficient Convex Optimization Approach to 3D Non-rigid MR-TRUS Registration. [[PUB](https://doi.org/10.1007/978-3-642-40811-3_25)] [**`medi.`**]
- FLOOR: Fusing Locally Optimal Registrations. [[PUB](https://doi.org/10.1007/978-3-642-40760-4_25)] [**`medi.`**]
- Global Registration of Ultrasound to MRI Using the LC2 Metric for Enabling Neurosurgical Guidance. [[PUB](https://doi.org/10.1007/978-3-642-40811-3_5)] [**`medi.`**]
- Improving 2D-3D Registration Optimization Using Learned Prostate Motion Data. [[PUB](https://doi.org/10.1007/978-3-642-40763-5_16)]
- Inter-operative Trajectory Registration for Endoluminal Video Synchronization: Application to Biopsy Site Re-localization. [[PUB](https://doi.org/10.1007/978-3-642-40811-3_47)] [**`medi.`**]
- Iterative Closest Curve: A Framework for Curvilinear Structure Registration Application to 2D/3D Coronary Arteries Registration. [[PUB](https://doi.org/10.1007/978-3-642-40811-3_23)] [**`medi.`**]
- Large Deformation Diffeomorphic Registration of Diffusion-Weighted Images with Explicit Orientation Optimization. [[PUB](https://doi.org/10.1007/978-3-642-40763-5_4)]
- Learning Nonrigid Deformations for Constrained Multi-modal Image Registration. [[PUB](https://doi.org/10.1007/978-3-642-40760-4_22)] [**`medi.`**]
- Left-Invariant Metrics for Diffeomorphic Image Registration with Spatially-Varying Regularisation. [[PUB](https://doi.org/10.1007/978-3-642-40811-3_26)] [**`medi.`**]
- Multi-atlas Segmentation without Registration: A Supervoxel-Based Approach. [[PUB](https://doi.org/10.1007/978-3-642-40760-4_67)]
- Non-rigid 2D-3D Medical Image Registration Using Markov Random Fields. [[PUB](https://doi.org/10.1007/978-3-642-40760-4_21)] [**`medi.`**]
- Non-Rigid 2D-3D Registration Using Anisotropic Error Ellipsoids to Account for Projection Uncertainties during Aortic Surgery. [[PUB](https://doi.org/10.1007/978-3-642-40760-4_23)]
- Particle-Guided Image Registration. [[PUB](https://doi.org/10.1007/978-3-642-40760-4_26)]
- Quantitative Airway Analysis in Longitudinal Studies Using Groupwise Registration and 4D Optimal Surfaces. [[PUB](https://doi.org/10.1007/978-3-642-40763-5_36)] [**`medi.`**]
- Random Walks with Efficient Search and Contextually Adapted Image Similarity for Deformable Registration. [[PUB](https://doi.org/10.1007/978-3-642-40763-5_6)] [**`medi.`**]
- Registration of a Validated Mechanical Atlas of Middle Ear for Surgical Simulation. [[PUB](https://doi.org/10.1007/978-3-642-40760-4_42)] [**`medi.`**]
- Registration of Free-Breathing 3D+t Abdominal Perfusion CT Images via Co-segmentation. [[PUB](https://doi.org/10.1007/978-3-642-40763-5_13)] [**`medi.`**]
- Respiratory Motion Correction in Dynamic-MRI: Application to Small Bowel Motility Quantification during Free Breathing. [[PUB](https://doi.org/10.1007/978-3-642-40763-5_17)] [**`medi.`**]
- Sparse Scale-Space Decomposition of Volume Changes in Deformations Fields. [[PUB](https://doi.org/10.1007/978-3-642-40763-5_41)] [**`medi.`**]
- Statistical Shape Model to 3D Ultrasound Registration for Spine Interventions Using Enhanced Local Phase Features. [[PUB](https://doi.org/10.1007/978-3-642-40763-5_45)] [**`medi.`**]
- System and Method for 3-D/3-D Registration between Non-contrast-enhanced CBCT and Contrast-Enhanced CT for Abdominal Aortic Aneurysm Stenting. [[PUB](https://doi.org/10.1007/978-3-642-40811-3_48)] [**`medi.`**]
- Unsupervised Deep Feature Learning for Deformable Registration of MR Brain Images. [[PUB](https://doi.org/10.1007/978-3-642-40763-5_80)]
- Weighted Functional Boxplot with Application to Statistical Atlas Construction. [[PUB](https://doi.org/10.1007/978-3-642-40760-4_73)] [**`medi.`**]

### IPMI
- Bayesian Estimation of Regularization and Atlas Building in Diffeomorphic Image Registration. [[PUB](https://doi.org/10.1007/978-3-642-38868-2_4)] [**`medi.`**]
- Edge- and Detail-Preserving Sparse Image Representations for Deformable Registration of Chest MRI and CT Volumes. [[PUB](https://doi.org/10.1007/978-3-642-38868-2_39)] [**`medi.`**]
- Hyperbolic Harmonic Brain Surface Registration with Curvature-Based Landmark Matching. [[PUB](https://doi.org/10.1007/978-3-642-38868-2_14)]
- Joint Co-segmentation and Registration of 3D Ultrasound Images. [[PUB](https://doi.org/10.1007/978-3-642-38868-2_23)] [**`medi.`**]
- Joint Learning of Appearance and Transformation for Predicting Brain MR Image Registration. [[PUB](https://doi.org/10.1007/978-3-642-38868-2_42)] [**`medi.`**]
- Multimodal Surface Matching: Fast and Generalisable Cortical Registration Using Discrete Optimisation. [[PUB](https://doi.org/10.1007/978-3-642-38868-2_40)] [**`medi.`**]

### MM
- Sim-min-hash: an efficient matching technique for linking large image collections. [[PUB](https://doi.org/10.1145/2502081.2502152)]

## 2012

### CVPR
- A contextual maximum likelihood framework for modeling image registration. [[PUB](https://doi.org/10.1109/CVPR.2012.6247902)]
- A learning based deformable template matching method for automatic rib centerline extraction and labeling in CT images. [[PUB](https://doi.org/10.1109/CVPR.2012.6247774)] [**`medi.`**]
- From label fusion to correspondence fusion: A new approach to unbiased groupwise registration. [[PUB](https://doi.org/10.1109/CVPR.2012.6247771)] [**`medi.`**]
- Hierarchical matching with side information for image classification. [[PUB](https://doi.org/10.1109/CVPR.2012.6248083)]
- Image matching using local symmetry features. [[PUB](https://doi.org/10.1109/CVPR.2012.6247677)]
- Layered segmentation and optical flow estimation over time. [[PUB](https://doi.org/10.1109/CVPR.2012.6247873)]
- Multi view registration for novelty/background separation. [[PUB](https://doi.org/10.1109/CVPR.2012.6247746)]
- Optical flow in the presence of spatially-varying motion blur. [[PUB](https://doi.org/10.1109/CVPR.2012.6247871)] [**`oth.`**]
- Robust non-rigid registration of 2D and 3D graphs. [[PUB](https://doi.org/10.1109/CVPR.2012.6247776)] [**`medi.`**]
- Robust nonrigid ICP using outlier-sparsity regularization. [[PUB](https://doi.org/10.1109/CVPR.2012.6247673)]
- Structure and motion from scene registration. [[PUB](https://doi.org/10.1109/CVPR.2012.6247830)]

### ECCV
- A Naturalistic Open Source Movie for Optical Flow Evaluation. [[PUB](https://doi.org/10.1007/978-3-642-33783-3_44)] [**`oth.`**]
- A Novel Material-Aware Feature Descriptor for Volumetric Image Registration in Diffusion Tensor Space. [[PUB](https://doi.org/10.1007/978-3-642-33765-9_36)]
- Efficient Nonlocal Regularization for Optical Flow. [[PUB](https://doi.org/10.1007/978-3-642-33718-5_26)] [**`oth.`**]
- Global Optimization of Object Pose and Motion from a Single Rolling Shutter Image with Automatic 2D-3D Matching. [[PUB](https://doi.org/10.1007/978-3-642-33718-5_33)] [**`pc.`**]
- In Defence of RANSAC for Outlier Rejection in Deformable Registration. [[PUB](https://doi.org/10.1007/978-3-642-33765-9_20)]
- Match Graph Construction for Large Image Databases. [[PUB](https://doi.org/10.1007/978-3-642-33718-5_20)]
- MatchMiner: Efficient Spanning Structure Mining in Large Image Collections. [[PUB](https://doi.org/10.1007/978-3-642-33709-3_4)]
- Morphable Displacement Field Based Image Matching for Face Recognition across Pose. [[PUB](https://doi.org/10.1007/978-3-642-33718-5_8)] [**`oth.`**]
- Non-rigid Shape Registration: A Single Linear Least Squares Framework. [[PUB](https://doi.org/10.1007/978-3-642-33786-4_20)]
- Scale Invariant Optical Flow. [[PUB](https://doi.org/10.1007/978-3-642-33709-3_28)] [**`oth.`**]
- Spectral Demons - Image Registration via Global Spectral Correspondence. [[PUB](https://doi.org/10.1007/978-3-642-33709-3_3)]
- Stixels Motion Estimation without Optical Flow Computation. [[PUB](https://doi.org/10.1007/978-3-642-33783-3_38)] [**`oth.`**]

### TPAMI
- Convergent Iterative Closest-Point Algorithm to Accomodate Anisotropic and Inhomogenous Localization Error. [[PUB](https://doi.org/10.1109/TPAMI.2011.248)]
- Image Restoration by Matching Gradient Distributions. [[PUB](https://doi.org/10.1109/TPAMI.2011.166)] [**`nat.`**]
- Motion Detail Preserving Optical Flow Estimation. [[PUB](https://doi.org/10.1109/TPAMI.2011.236)] [**`oth.`**]
- Multidimensional Scaling for Matching Low-Resolution Face Images. [[PUB](https://doi.org/10.1109/TPAMI.2011.278)] [**`dep.`**]
- Nonlinear Shape Registration without Correspondences. [[PUB](https://doi.org/10.1109/TPAMI.2011.200)]
- Unsupervised Image Matching Based on Manifold Alignment. [[PUB](https://doi.org/10.1109/TPAMI.2011.229)] [**`oth.`**]

### IJCV
- Diffeomorphic 3D Image Registration via Geodesic Shooting Using an Efficient Adjoint Calculation. [[PUB](https://doi.org/10.1007/s11263-011-0481-8)]
- Physical Scale Keypoints: Matching and Registration for Combined Intensity/Range Images. [[PUB](https://doi.org/10.1007/s11263-011-0469-4)] [**`pc.`**]
- Sparse Occlusion Detection with Optical Flow. [[PUB](https://doi.org/10.1007/s11263-011-0490-7)] [**`oth.`**]

### TMI
- A Comprehensive Cardiac Motion Estimation Framework Using Both Untagged and 3-D Tagged MR Images Based on Nonrigid Registration. [[PUB](https://doi.org/10.1109/TMI.2012.2188104)]
- Automated Brain Structure Segmentation Based on Atlas Registration and Appearance Models. [[PUB](https://doi.org/10.1109/TMI.2011.2168420)] [**`medi.`**]
- Automated Motion Correction for In Vivo Optical Projection Tomography. [[PUB](https://doi.org/10.1109/TMI.2012.2188836)] [**`medi.`**]
- Automatic Construction of Parts+Geometry Models for Initializing Groupwise Registration. [[PUB](https://doi.org/10.1109/TMI.2011.2169077)]
- Automatic Renal Cortex Segmentation Using Implicit Shape Registration and Novel Multiple Surfaces Graph Search. [[PUB](https://doi.org/10.1109/TMI.2012.2203922)] [**`medi.`**]
- Constrained Registration for Motion Compensation in Atrial Fibrillation Ablation Procedures. [[PUB](https://doi.org/10.1109/TMI.2011.2181184)] [**`medi.`**]
- Erratum to &quot;Automatic Renal Cortex Segmentation Using Implicit Shape Registration and Novel Multiple Surfaces Graph Search&quot;. [[PUB](https://doi.org/10.1109/TMI.2012.2229852)] [**`medi.`**]
- Estimation of Mouse Organ Locations Through Registration of a Statistical Mouse Atlas With Micro-CT Images. [[PUB](https://doi.org/10.1109/TMI.2011.2165294)] [**`medi.`**]
- Fiducial Optimization for Minimal Target Registration Error in Image-Guided Neurosurgery. [[PUB](https://doi.org/10.1109/TMI.2011.2175939)] [**`medi.`**]
- Fully Automated Attenuation Measurement and Motion Correction in FLIP Image Sequences. [[PUB](https://doi.org/10.1109/TMI.2011.2171497)] [**`medi.`**]
- GLISTR: Glioma Image Segmentation and Registration. [[PUB](https://doi.org/10.1109/TMI.2012.2210558)]
- Group-Wise Registration of Point Sets for Statistical Shape Models. [[PUB](https://doi.org/10.1109/TMI.2012.2202913)]
- Image Similarity and Tissue Overlaps as Surrogates for Image Registration Accuracy: Widely Used but Unreliable. [[PUB](https://doi.org/10.1109/TMI.2011.2163944)] [**`medi.`**]
- Intraoperative Image-based Multiview 2D/3D Registration for Image-Guided Orthopaedic Surgery: Incorporation of Fiducial-Based C-Arm Tracking and GPU-Acceleration. [[PUB](https://doi.org/10.1109/TMI.2011.2176555)]
- Motion Correction in Dual Gated Cardiac PET Using Mass-Preserving Image Registration. [[PUB](https://doi.org/10.1109/TMI.2011.2175402)] [**`medi.`**]
- Multi-Modal Image Registration Based on Gradient Orientations of Minimal Uncertainty. [[PUB](https://doi.org/10.1109/TMI.2012.2218116)] [**`medi.`**]
- Nonrigid 2D/3D Registration of Coronary Artery Models With Live Fluoroscopy for Guidance of Cardiac Interventions. [[PUB](https://doi.org/10.1109/TMI.2012.2195009)]
- Registration of 3D Ultrasound Through an Air-Tissue Boundary. [[PUB](https://doi.org/10.1109/TMI.2012.2215049)] [**`medi.`**]
- Registration of Images With Varying Topology Using Embedded Maps. [[PUB](https://doi.org/10.1109/TMI.2011.2178609)]
- RERBEE: Robust Efficient Registration via Bifurcations and Elongated Elements Applied to Retinal Fluorescein Angiogram Sequences. [[PUB](https://doi.org/10.1109/TMI.2011.2167517)] [**`medi.`**]
- Simultaneous Nonrigid Registration, Segmentation, and Tumor Detection in MRI Guided Cervical Cancer Radiation Therapy. [[PUB](https://doi.org/10.1109/TMI.2012.2186976)] [**`medi.`**]
- Tissue Tracking and Registration for Image-Guided Surgery. [[PUB](https://doi.org/10.1109/TMI.2012.2212718)] [**`medi.`**]
- Tracking Pylorus in Ultrasonic Image Sequences With Edge-Based Optical Flow. [[PUB](https://doi.org/10.1109/TMI.2012.2183884)]

### MIA
- A review of 3D/2D registration methods for image-guided interventions. [[PUB](https://doi.org/10.1016/j.media.2010.03.005)]
- A spline-based non-linear diffeomorphism for multimodal prostate registration. [[PUB](https://doi.org/10.1016/j.media.2012.04.006)]
- An atlas-based geometry pipeline for cardiac Hermite model construction and diffusion tensor reorientation. [[PUB](https://doi.org/10.1016/j.media.2012.06.005)]
- Biomechanically constrained groupwise ultrasound to CT registration of the lumbar spine. [[PUB](https://doi.org/10.1016/j.media.2010.07.008)] [**`medi.`**]
- Entropy and Laplacian images: Structural representations for multi-modal registration. [[PUB](https://doi.org/10.1016/j.media.2011.03.001)] [**`medi.`**]
- Estimation of slipping organ motion by registration with direction-dependent regularization. [[PUB](https://doi.org/10.1016/j.media.2011.06.007)]
- Mass preserving image registration for lung CT. [[PUB](https://doi.org/10.1016/j.media.2011.11.001)]
- MIND: Modality independent neighbourhood descriptor for multi-modal deformable registration. [[PUB](https://doi.org/10.1016/j.media.2012.05.008)] [**`medi.`**]
- Mitral annulus segmentation from four-dimensional ultrasound using a valve state predictor and constrained optical flow. [[PUB](https://doi.org/10.1016/j.media.2011.11.006)]
- MR to ultrasound registration for image-guided prostate interventions. [[PUB](https://doi.org/10.1016/j.media.2010.11.003)] [**`medi.`**]
- MRI to X-ray mammography registration using a volume-preserving affine transformation. [[PUB](https://doi.org/10.1016/j.media.2012.03.001)]
- Multi-modal registration of speckle-tracked freehand 3D ultrasound to CT in the lumbar spine. [[PUB](https://doi.org/10.1016/j.media.2011.07.006)] [**`medi.`**]
- Real-time image-based rigid registration of three-dimensional ultrasound. [[PUB](https://doi.org/10.1016/j.media.2011.10.004)]
- Reconstruction of fetal brain MRI with intensity matching and complete outlier removal. [[PUB](https://doi.org/10.1016/j.media.2012.07.004)] [**`medi.`**]
- Registration of 3D trans-esophageal echocardiography to X-ray fluoroscopy using image-based probe tracking. [[PUB](https://doi.org/10.1016/j.media.2011.05.003)]
- Segmentation and quantification of the aortic arch using joint 3D model-based segmentation and elastic image registration. [[PUB](https://doi.org/10.1016/j.media.2012.05.010)]
- Supervised quality assessment of medical image registration: Application to intra-patient CT lung registration. [[PUB](https://doi.org/10.1016/j.media.2012.06.010)] [**`medi.`**]
- Ultrasound-fluoroscopy registration for prostate brachytherapy dosimetry. [[PUB](https://doi.org/10.1016/j.media.2012.06.001)]

### MICCAI
- 3D Ultrasound-CT Registration in Orthopaedic Trauma Using GMM Registration with Optimized Particle Simulation-Based Data Reduction. [[PUB](https://doi.org/10.1007/978-3-642-33418-4_11)] [**`medi.`**]
- A Novel Approach for Global Lung Registration Using 3D Markov-Gibbs Appearance Model. [[PUB](https://doi.org/10.1007/978-3-642-33418-4_15)] [**`medi.`**]
- An Efficient and Robust Algorithm for Parallel Groupwise Registration of Bone Surfaces. [[PUB](https://doi.org/10.1007/978-3-642-33454-2_21)] [**`medi.`**]
- Analytic Regularization of Uniform Cubic B-spline Deformation Fields. [[PUB](https://doi.org/10.1007/978-3-642-33418-4_16)]
- Atlas Construction via Dictionary Learning and Group Sparsity. [[PUB](https://doi.org/10.1007/978-3-642-33415-3_31)] [**`medi.`**]
- Automated Diffeomorphic Registration of Anatomical Structures with Rigid Parts: Application to Dynamic Cervical MRI. [[PUB](https://doi.org/10.1007/978-3-642-33418-4_21)] [**`medi.`**]
- Automated Skeleton Based Multi-modal Deformable Registration of Head&amp;Neck Datasets. [[PUB](https://doi.org/10.1007/978-3-642-33418-4_9)] [**`medi.`**]
- Direct 3D Ultrasound to Video Registration Using Photoacoustic Effect. [[PUB](https://doi.org/10.1007/978-3-642-33418-4_68)] [**`medi.`**]
- Estimation and Reduction of Target Registration Error. [[PUB](https://doi.org/10.1007/978-3-642-33454-2_18)] [**`medi.`**]
- Fast Diffusion Tensor Registration with Exact Reorientation and Regularization. [[PUB](https://doi.org/10.1007/978-3-642-33418-4_18)] [**`medi.`**]
- Globally Optimal Deformable Registration on a Minimum Spanning Tree Using Dense Displacement Sampling. [[PUB](https://doi.org/10.1007/978-3-642-33454-2_15)] [**`medi.`**]
- Groupwise Rigid Registration of Wrist Bones. [[PUB](https://doi.org/10.1007/978-3-642-33418-4_20)] [**`medi.`**]
- Hierarchical Attribute-Guided Symmetric Diffeomorphic Registration for MR Brain Images. [[PUB](https://doi.org/10.1007/978-3-642-33418-4_12)] [**`medi.`**]
- Initialising Groupwise Non-rigid Registration Using Multiple Parts+Geometry Models. [[PUB](https://doi.org/10.1007/978-3-642-33454-2_20)] [**`medi.`**]
- Joint T1 and Brain Fiber Log-Demons Registration Using Currents to Model Geometry. [[PUB](https://doi.org/10.1007/978-3-642-33418-4_8)] [**`medi.`**]
- Joint Tumor Segmentation and Dense Deformable Registration of Brain MR Images. [[PUB](https://doi.org/10.1007/978-3-642-33418-4_80)] [**`medi.`**]
- Large Deformation Diffeomorphic Registration of Diffusion-Weighted Images. [[PUB](https://doi.org/10.1007/978-3-642-33418-4_22)]
- Longitudinal Image Registration with Non-uniform Appearance Change. [[PUB](https://doi.org/10.1007/978-3-642-33454-2_35)] [**`medi.`**]
- Lung Registration with Improved Fissure Alignment by Integration of Pulmonary Lobe Segmentation. [[PUB](https://doi.org/10.1007/978-3-642-33418-4_10)] [**`medi.`**]
- Regional Manifold Learning for Deformable Registration of Brain MR Images. [[PUB](https://doi.org/10.1007/978-3-642-33454-2_17)]
- Registration Accuracy: How Good Is Good Enough? A Statistical Power Calculation Incorporating Image Registration Uncertainty. [[PUB](https://doi.org/10.1007/978-3-642-33418-4_79)] [**`medi.`**]
- Registration and Analysis of White Matter Group Differences with a Multi-fiber Model. [[PUB](https://doi.org/10.1007/978-3-642-33454-2_39)]
- Registration of 3D Fetal Brain US and MRI. [[PUB](https://doi.org/10.1007/978-3-642-33418-4_82)] [**`medi.`**]
- Registration of Brainstem Surfaces in Adolescent Idiopathic Scoliosis Using Discrete Ricci Flow. [[PUB](https://doi.org/10.1007/978-3-642-33418-4_19)] [**`medi.`**]
- Registration Using Sparse Free-Form Deformations. [[PUB](https://doi.org/10.1007/978-3-642-33418-4_81)] [**`medi.`**]
- Robust Motion Correction in the Frequency Domain of Cardiac MR Stress Perfusion Sequences. [[PUB](https://doi.org/10.1007/978-3-642-33415-3_82)] [**`medi.`**]
- Selection of Optimal Hyper-Parameters for Estimation of Uncertainty in MRI-TRUS Registration of the Prostate. [[PUB](https://doi.org/10.1007/978-3-642-33454-2_14)] [**`medi.`**]
- Simultaneous Multiscale Polyaffine Registration by Incorporating Deformation Statistics. [[PUB](https://doi.org/10.1007/978-3-642-33418-4_17)] [**`medi.`**]
- Topology Preserving Atlas Construction from Shape Data without Correspondence Using Sparse Parameters. [[PUB](https://doi.org/10.1007/978-3-642-33454-2_28)] [**`medi.`**]
- Unbiased Groupwise Registration of White Matter Tractography. [[PUB](https://doi.org/10.1007/978-3-642-33454-2_16)] [**`medi.`**]

### MM
- A study on making camera trajectory from panorama watching manipulation. [[PUB](https://doi.org/10.1145/2393347.2396409)] [**`oth.`**]
- Automatic music video generation: cross matching of music and image. [[PUB](https://doi.org/10.1145/2393347.2396495)] [**`data.`**]
- Cross matching of music and image. [[PUB](https://doi.org/10.1145/2393347.2396325)] [**`data.`**]
- Scenario-driven interactive panorama video delivery: promptly watch and share enjoyable parts of an event. [[PUB](https://doi.org/10.1145/2393347.2396456)] [**`oth.`**]

### AISTATS
- Minimax hypothesis testing for curve registration. [[PUB](http://proceedings.mlr.press/v22/collier12.html)]
- Wilks&apos; phenomenon and penalized likelihood-ratio test for nonparametric curve registration. [[PUB](http://proceedings.mlr.press/v22/dalalyan12.html)]

### TC
- A Comparison of FPGA and GPU for Real-Time Phase-Based Optical Flow, Stereo, and Local Image Features. [[PUB](https://doi.org/10.1109/TC.2011.120)] [**`oth.`**]

## 2011

### CVPR
- A polar representation of motion and implications for optical flow. [[PUB](https://doi.org/10.1109/CVPR.2011.5995419)] [**`oth.`**]
- Constructing image panoramas using dual-homography warping. [[PUB](https://doi.org/10.1109/CVPR.2011.5995433)] [**`oth.`**]
- Efficient groupwise non-rigid registration of textured surfaces. [[PUB](https://doi.org/10.1109/CVPR.2011.5995632)] [**`pc.`**]
- Feature- and depth-supported modified total variation optical flow for 3D motion field estimation in real scenes. [[PUB](https://doi.org/10.1109/CVPR.2011.5995633)] [**`oth.`**]
- Global temporal registration of multiple non-rigid surface sequences. [[PUB](https://doi.org/10.1109/CVPR.2011.5995438)]
- Graph embedding discriminant analysis on Grassmannian manifolds for improved image set matching. [[PUB](https://doi.org/10.1109/CVPR.2011.5995564)]
- Landmark/image-based deformable registration of gene expression data. [[PUB](https://doi.org/10.1109/CVPR.2011.5995708)] [**`medi.`**]
- Matching 2D image lines to 3D models: Two improvements and a new algorithm. [[PUB](https://doi.org/10.1109/CVPR.2011.5995557)]
- Multiview registration via graph diffusion of dual quaternions. [[PUB](https://doi.org/10.1109/CVPR.2011.5995565)] [**`pc.`**]
- Occlusion boundary detection and figure/ground assignment from optical flow. [[PUB](https://doi.org/10.1109/CVPR.2011.5995364)]
- Optimal similarity registration of volumetric images. [[PUB](https://doi.org/10.1109/CVPR.2011.5995337)]
- Predicting image matching using affine distortion models. [[PUB](https://doi.org/10.1109/CVPR.2011.5995389)] [**`oth.`**]
- Registration for 3D surfaces with large deformations using quasi-conformal curvature flow. [[PUB](https://doi.org/10.1109/CVPR.2011.5995410)]
- Registration of camera captured documents under non-rigid deformation. [[PUB](https://doi.org/10.1109/CVPR.2011.5995625)]
- Robust point set registration using EM-ICP with information-theoretically optimal outlier handling. [[PUB](https://doi.org/10.1109/CVPR.2011.5995744)] [**`pc.`**]
- Where&apos;s Waldo: Matching people in images of crowds. [[PUB](https://doi.org/10.1109/CVPR.2011.5995546)] [**`nat.`**]

### ICCV
- A general preconditioning scheme for difference measures in deformable registration. [[PUB](https://doi.org/10.1109/ICCV.2011.6126224)] [**`medi.`**]
- A new distance for scale-invariant 3D shape recognition and registration. [[PUB](https://doi.org/10.1109/ICCV.2011.6126236)] [**`data.`**]
- Correspondence free registration through a point-to-model distance minimization. [[PUB](https://doi.org/10.1109/ICCV.2011.6126491)] [**`pc.`**]
- Fast image-based localization using direct 2D-to-3D matching. [[PUB](https://doi.org/10.1109/ICCV.2011.6126302)] [**`pc.`**]
- Fast template matching in non-linear tone-mapped images. [[PUB](https://doi.org/10.1109/ICCV.2011.6126389)]
- Locally rigid globally non-rigid surface registration. [[PUB](https://doi.org/10.1109/ICCV.2011.6126411)]
- Modeling temporal coherence for optical flow. [[PUB](https://doi.org/10.1109/ICCV.2011.6126359)]
- Optical flow estimation using learned sparse model. [[PUB](https://doi.org/10.1109/ICCV.2011.6126522)]
- Robust topological features for deformation invariant image matching. [[PUB](https://doi.org/10.1109/ICCV.2011.6126538)]

### TPAMI
- Energy Normalization for Pose-Invariant Face Recognition Based on MRF Model Image Matching. [[PUB](https://doi.org/10.1109/TPAMI.2010.209)] [**`oth.`**]
- Higher-Dimensional Affine Registration and Vision Applications. [[PUB](https://doi.org/10.1109/TPAMI.2010.219)] [**`pc.`**]
- Intensity-Based Image Registration by Nonparametric Local Smoothing. [[PUB](https://doi.org/10.1109/TPAMI.2011.26)]
- Large Displacement Optical Flow: Descriptor Matching in Variational Motion Estimation. [[PUB](https://doi.org/10.1109/TPAMI.2010.143)] [**`oth.`**]
- Penalizing Closest Point Sharing for Automatic Free Form Shape Registration. [[PUB](https://doi.org/10.1109/TPAMI.2010.207)]
- Rigid and Articulated Point Registration with Expectation Conditional Maximization. [[PUB](https://doi.org/10.1109/TPAMI.2010.94)]
- Robust Multiscale Stereo Matching from Fundus Images with Radiometric Differences. [[PUB](https://doi.org/10.1109/TPAMI.2011.69)]
- Robust Point Set Registration Using Gaussian Mixture Models. [[PUB](https://doi.org/10.1109/TPAMI.2010.223)] [**`pc.`**]
- Video Registration Using Dynamic Textures. [[PUB](https://doi.org/10.1109/TPAMI.2010.61)] [**`oth.`**]

### IJCV
- Fast and Accurate 3D Face Recognition - Using Registration to an Intrinsic Coordinate System and Fusion of Multiple Region Classifiers. [[PUB](https://doi.org/10.1007/s11263-011-0426-2)]
- Feature-Driven Direct Non-Rigid Image Registration. [[PUB](https://doi.org/10.1007/s11263-010-0407-x)]
- Geometric Latent Dirichlet Allocation on a Matching Graph for Large-scale Image Datasets. [[PUB](https://doi.org/10.1007/s11263-010-0363-5)]
- iLogDemons: A Demons-Based Registration Algorithm for Tracking Incompressible Elastic Biological Tissues. [[PUB](https://doi.org/10.1007/s11263-010-0405-z)]
- Model-Based Multiple Rigid Object Detection and Registration in Unstructured Range Data. [[PUB](https://doi.org/10.1007/s11263-010-0401-3)]
- Orientation-Matching Minimization for Image Denoising and Inpainting. [[PUB](https://doi.org/10.1007/s11263-010-0371-5)]

### TMI
- A Four-Dimensional Registration Algorithm With Application to Joint Correction of Motion and Slice Timing in fMRI. [[PUB](https://doi.org/10.1109/TMI.2011.2131152)] [**`medi.`**]
- A Meta Method for Image Matching. [[PUB](https://doi.org/10.1109/TMI.2011.2119326)]
- A Nonconservative Lagrangian Framework for Statistical Fluid Registration - SAFIRA. [[PUB](https://doi.org/10.1109/TMI.2010.2067451)]
- A Nonrigid Registration Framework Using Spatially Encoded Mutual Information and Free-Form Deformations. [[PUB](https://doi.org/10.1109/TMI.2011.2150240)] [**`medi.`**]
- A Supervised Framework for the Registration and Segmentation of White Matter Fiber Tracts. [[PUB](https://doi.org/10.1109/TMI.2010.2067222)] [**`medi.`**]
- Accelerating Image Registration With the Johnson-Lindenstrauss Lemma: Application to Imaging 3-D Neural Ultrastructure With Electron Microscopy. [[PUB](https://doi.org/10.1109/TMI.2011.2125797)] [**`medi.`**]
- Automatic Nonrigid Calibration of Image Registration for Real Time MR-Guided HIFU Ablations of Mobile Organs. [[PUB](https://doi.org/10.1109/TMI.2011.2144615)]
- Bias Field Inconsistency Correction of Motion-Scattered Multislice MRI for Improved 3D Image Reconstruction. [[PUB](https://doi.org/10.1109/TMI.2011.2143724)]
- Correction to &quot;Spline-Based Cardiac Motion Tracking Using Velocity-Encoded Magnetic Resonance Imaging&quot;. [[PUB](https://doi.org/10.1109/TMI.2010.2102430)] [**`medi.`**]
- Deformable Registration of Glioma Images Using EM Algorithm and Diffusion Reaction Modeling. [[PUB](https://doi.org/10.1109/TMI.2010.2078833)]
- Diffeomorphic Brain Registration Under Exhaustive Sulcal Constraints. [[PUB](https://doi.org/10.1109/TMI.2011.2108665)] [**`medi.`**]
- Diffeomorphic Image Registration of Diffusion MRI Using Spherical Harmonics. [[PUB](https://doi.org/10.1109/TMI.2010.2095027)]
- Erratum to &quot;General Approach to First-Order Error Prediction in Rigid Point Registration&quot;. [[PUB](https://doi.org/10.1109/TMI.2011.2173637)] [**`medi.`**]
- Evaluation of Registration Methods on Thoracic CT: The EMPIRE10 Challenge. [[PUB](https://doi.org/10.1109/TMI.2011.2158349)]
- General Approach to First-Order Error Prediction in Rigid Point Registration. [[PUB](https://doi.org/10.1109/TMI.2010.2091513)] [**`medi.`**]
- Motion Correction and Attenuation Correction for Respiratory Gated PET Images. [[PUB](https://doi.org/10.1109/TMI.2010.2078514)] [**`medi.`**]
- Motion-Induced Phase Error Estimation and Correction in 3D Diffusion Tensor Imaging. [[PUB](https://doi.org/10.1109/TMI.2011.2158654)] [**`medi.`**]
- Multichannel Image Registration by Feature-Based Information Fusion. [[PUB](https://doi.org/10.1109/TMI.2010.2093908)] [**`medi.`**]
- Point Set Registration Using Havrda-Charvat-Tsallis Entropy Measures. [[PUB](https://doi.org/10.1109/TMI.2010.2086065)]
- Simultaneous Multi-scale Registration Using Large Deformation Diffeomorphic Metric Mapping. [[PUB](https://doi.org/10.1109/TMI.2011.2146787)] [**`medi.`**]
- Statistical Modeling of 4D Respiratory Lung Motion Using Diffeomorphic Image Registration. [[PUB](https://doi.org/10.1109/TMI.2010.2076299)] [**`medi.`**]

### MIA
- A curvelet-based patient-specific prior for accurate multi-modal brain image rigid registration. [[PUB](https://doi.org/10.1016/j.media.2010.08.004)] [**`medi.`**]
- A non-rigid registration method for serial lower extremity hybrid SPECT/CT imaging. [[PUB](https://doi.org/10.1016/j.media.2010.08.002)] [**`medi.`**]
- Active deformation fields: Dense deformation field estimation for atlas-based segmentation using the active contour framework. [[PUB](https://doi.org/10.1016/j.media.2011.05.008)] [**`oth.`**]
- An integrated approach to segmentation and nonrigid registration for application in image-guided pelvic radiotherapy. [[PUB](https://doi.org/10.1016/j.media.2011.05.010)] [**`medi.`**]
- DRAMMS: Deformable registration via attribute matching and mutual-saliency weighting. [[PUB](https://doi.org/10.1016/j.media.2010.07.002)] [**`medi.`**]
- Geometrical analysis of registration errors in point-based rigid-body registration using invariants. [[PUB](https://doi.org/10.1016/j.media.2010.07.010)] [**`pc.`**]
- Hierarchical adaptive local affine registration for fast and robust respiratory motion estimation. [[PUB](https://doi.org/10.1016/j.media.2011.02.009)]
- Nonlinear registration of longitudinal images and measurement of change in regions of interest. [[PUB](https://doi.org/10.1016/j.media.2011.02.005)] [**`medi.`**]
- Nonrigid registration of dynamic medical imaging data using nD + t B-splines and a groupwise optimization approach. [[PUB](https://doi.org/10.1016/j.media.2010.10.003)] [**`medi.`**]
- Pseudo ground truth based nonrigid registration of myocardial perfusion MRI. [[PUB](https://doi.org/10.1016/j.media.2011.02.001)] [**`medi.`**]
- Rigid-body point-based registration: The distribution of the target registration error when the fiducial registration errors are given. [[PUB](https://doi.org/10.1016/j.media.2011.01.001)] [**`pc.`**]
- Self-encoded marker for optical prospective head motion correction in MRI. [[PUB](https://doi.org/10.1016/j.media.2011.05.018)] [**`medi.`**]
- Semi-automatic construction of reference standards for evaluation of image registration. [[PUB](https://doi.org/10.1016/j.media.2010.07.005)]

### MICCAI
- 1D-3D Registration for Functional Nuclear Imaging. [[PUB](https://doi.org/10.1007/978-3-642-23623-5_29)]
- 2D Image Registration in CT Images Using Radial Image Descriptors. [[PUB](https://doi.org/10.1007/978-3-642-23629-7_74)] [**`medi.`**]
- Automated Registration of Whole-Body Follow-Up MicroCT Data of Mice. [[PUB](https://doi.org/10.1007/978-3-642-23629-7_63)] [**`medi.`**]
- Deformable Registration of Bronchoscopic Video Sequences to CT Volumes with Guaranteed Smooth Output. [[PUB](https://doi.org/10.1007/978-3-642-23623-5_3)] [**`medi.`**]
- Deformable Registration of High-Resolution and Cine MR Tongue Images. [[PUB](https://doi.org/10.1007/978-3-642-23623-5_70)] [**`medi.`**]
- Diffusion Tensor Image Registration with Combined Tract and Tensor Features. [[PUB](https://doi.org/10.1007/978-3-642-23629-7_25)] [**`medi.`**]
- Estimating the 4D Respiratory Lung Motion by Spatiotemporal Registration and Building Super-Resolution Image. [[PUB](https://doi.org/10.1007/978-3-642-23623-5_67)]
- Estimation of Delivered Dose in Radiotherapy: The Influence of Registration Uncertainty. [[PUB](https://doi.org/10.1007/978-3-642-23623-5_69)]
- Evaluating Volumetric Brain Registration Performance Using Structural Connectivity Information. [[PUB](https://doi.org/10.1007/978-3-642-23629-7_64)] [**`medi.`**]
- Feasibility and Advantages of Diffusion Weighted Imaging Atlas Construction in Q-Space. [[PUB](https://doi.org/10.1007/978-3-642-23629-7_21)] [**`medi.`**]
- Geometry-Aware Multiscale Image Registration via OBBTree-Based Polyaffine Log-Demons. [[PUB](https://doi.org/10.1007/978-3-642-23629-7_77)] [**`medi.`**]
- Image-Based Device Tracking for the Co-registration of Angiography and Intravascular Ultrasound Images. [[PUB](https://doi.org/10.1007/978-3-642-23623-5_21)] [**`medi.`**]
- Joint Segmentation and Deformable Registration of Brain Scans Guided by a Tumor Growth Model. [[PUB](https://doi.org/10.1007/978-3-642-23629-7_65)] [**`medi.`**]
- Longitudinal Brain MRI Analysis with Uncertain Registration. [[PUB](https://doi.org/10.1007/978-3-642-23629-7_79)] [**`medi.`**]
- Model-Based Deformable Registration of Preoperative 3D to Intraoperative Low-Resolution 3D and 2D Sequences of MR Images. [[PUB](https://doi.org/10.1007/978-3-642-23623-5_58)] [**`medi.`**]
- Motion Compensated Magnetic Resonance Reconstruction Using Inverse-Consistent Deformable Registration: Application to Real-Time Cine Imaging. [[PUB](https://doi.org/10.1007/978-3-642-23623-5_71)] [**`medi.`**]
- Motion Correction and Parameter Estimation in dceMRI Sequences: Application to Colorectal Cancer. [[PUB](https://doi.org/10.1007/978-3-642-23623-5_60)] [**`medi.`**]
- Multi-feature Statistical Nonrigid Registration Using High-Dimensional Generalized Information Measures. [[PUB](https://doi.org/10.1007/978-3-642-23623-5_66)] [**`medi.`**]
- Non-local Shape Descriptor: A New Similarity Metric for Deformable Multi-modal Registration. [[PUB](https://doi.org/10.1007/978-3-642-23629-7_66)] [**`medi.`**]
- Personalized X-Ray Reconstruction of the Proximal Femur via Intensity-Based Non-rigid 2D-3D Registration. [[PUB](https://doi.org/10.1007/978-3-642-23629-7_73)]
- Point-to-Volume Registration of Prostate Implants to Ultrasound. [[PUB](https://doi.org/10.1007/978-3-642-23629-7_75)] [**`medi.`**]
- Preconditioned Stochastic Gradient Descent Optimisation for Monomodal Image Registration. [[PUB](https://doi.org/10.1007/978-3-642-23629-7_67)] [**`medi.`**]
- Random Walks for Deformable Image Registration. [[PUB](https://doi.org/10.1007/978-3-642-23629-7_68)] [**`medi.`**]
- Reconstruction of 3-D Histology Images by Simultaneous Deformable Registration. [[PUB](https://doi.org/10.1007/978-3-642-23629-7_71)] [**`medi.`**]
- Spatially Adaptive Log-Euclidean Polyaffine Registration Based on Sparse Matches. [[PUB](https://doi.org/10.1007/978-3-642-23629-7_72)]
- Spatio-Temporal Registration of Multiple Trajectories. [[PUB](https://doi.org/10.1007/978-3-642-23623-5_19)] [**`medi.`**]
- Towards Intra-operative Prostate Brachytherapy Dosimetry Based on Partial Seed Localization in Ultrasound and Registration to C-arm Fluoroscopy. [[PUB](https://doi.org/10.1007/978-3-642-23623-5_37)] [**`medi.`**]
- Towards Real-Time 3D US to CT Bone Image Registration Using Phase and Curvature Feature Based GMM Matching. [[PUB](https://doi.org/10.1007/978-3-642-23623-5_30)] [**`medi.`**]

### IPMI
- A Novel Longitudinal Atlas Construction Framework by Groupwise Registration of Subject Image Sequences. [[PUB](https://doi.org/10.1007/978-3-642-22092-0_24)] [**`medi.`**]
- A Unified Framework for Joint Segmentation, Nonrigid Registration and Tumor Detection: Application to MR-Guided Radiotherapy. [[PUB](https://doi.org/10.1007/978-3-642-22092-0_43)] [**`medi.`**]
- Automatic Part Selection for Groupwise Registration. [[PUB](https://doi.org/10.1007/978-3-642-22092-0_52)] [**`medi.`**]
- Landmark Matching Based Automatic Retinal Image Registration with Linear Programming and Self-similarities. [[PUB](https://doi.org/10.1007/978-3-642-22092-0_55)] [**`medi.`**]
- Multimodal Registration via Spatial-Context Mutual Information. [[PUB](https://doi.org/10.1007/978-3-642-22092-0_35)] [**`medi.`**]
- Reconstruction of 4D-CT from a Single Free-Breathing 3D-CT by Spatial-Temporal Image Registration. [[PUB](https://doi.org/10.1007/978-3-642-22092-0_56)] [**`medi.`**]
- Temporal Groupwise Registration for Motion Modeling. [[PUB](https://doi.org/10.1007/978-3-642-22092-0_53)] [**`medi.`**]
- White Matter Bundle Registration and Population Analysis Based on Gaussian Processes. [[PUB](https://doi.org/10.1007/978-3-642-22092-0_27)] [**`medi.`**]

### MM
- Robust image registration and tampering localization exploiting bag of features based forensic signature. [[PUB](https://doi.org/10.1145/2072298.2071985)]
- Social image tag recommendation by concept matching. [[PUB](https://doi.org/10.1145/2072298.2071969)]

## 2010

### CVPR
- A game-theoretic approach to fine surface registration without initial motion estimation. [[PUB](https://doi.org/10.1109/CVPR.2010.5540183)] [**`pc.`**]
- ABSORB: Atlas building by Self-Organized Registration and Bundling. [[PUB](https://doi.org/10.1109/CVPR.2010.5540007)]
- Asymmetric region-to-image matching for comparing images with generic object categories. [[PUB](https://doi.org/10.1109/CVPR.2010.5539923)] [**`oth.`**]
- Compression of surface registrations using Beltrami coefficients. [[PUB](https://doi.org/10.1109/CVPR.2010.5540017)]
- Dense non-rigid surface registration using high-order graph matching. [[PUB](https://doi.org/10.1109/CVPR.2010.5540189)]
- Diffeomorphic sulcal shape analysis for cortical surface registration. [[PUB](https://doi.org/10.1109/CVPR.2010.5540177)] [**`pc.`**]
- Generalized simultaneous registration and segmentation. [[PUB](https://doi.org/10.1109/CVPR.2010.5539809)] [**`nat.`**]
- Generating sharp panoramas from motion-blurred videos. [[PUB](https://doi.org/10.1109/CVPR.2010.5539938)] [**`oth.`**]
- Image atlas construction via intrinsic averaging on the manifold of images. [[PUB](https://doi.org/10.1109/CVPR.2010.5540035)] [**`medi.`**]
- Masked FFT registration. [[PUB](https://doi.org/10.1109/CVPR.2010.5540032)] [**`medi.`**]
- Natural gradients for deformable registration. [[PUB](https://doi.org/10.1109/CVPR.2010.5540019)] [**`medi.`**]
- Optical flow estimation with adaptive convolution kernel prior on discrete framework. [[PUB](https://doi.org/10.1109/CVPR.2010.5539953)] [**`oth.`**]
- Performance evaluation of color correction approaches for automatic multi-view image and video stitching. [[PUB](https://doi.org/10.1109/CVPR.2010.5540202)] [**`oth.`**]
- Point-based non-rigid surface registration with accuracy estimation. [[PUB](https://doi.org/10.1109/CVPR.2010.5540181)]
- Secrets of optical flow estimation and their principles. [[PUB](https://doi.org/10.1109/CVPR.2010.5539939)]
- Sparsity model for robust optical flow estimation at motion discontinuities. [[PUB](https://doi.org/10.1109/CVPR.2010.5539944)] [**`oth.`**]

### ECCV
- Adaptive Metric Registration of 3D Models to Non-rigid Image Trajectories. [[PUB](https://doi.org/10.1007/978-3-642-15558-1_7)]
- Critical Nets and Beta-Stable Features for Image Matching. [[PUB](https://doi.org/10.1007/978-3-642-15558-1_48)] [**`oth.`**]
- Dense Point Trajectories by GPU-Accelerated Large Displacement Optical Flow. [[PUB](https://doi.org/10.1007/978-3-642-15549-9_32)] [**`oth.`**]
- Estimation of 3D Object Structure, Motion and Rotation Based on 4D Affine Optical Flow Using a Multi-camera Array. [[PUB](https://doi.org/10.1007/978-3-642-15561-1_43)] [**`oth.`**]
- Membrane Nonrigid Image Registration. [[PUB](https://doi.org/10.1007/978-3-642-15552-9_55)]
- P2Pi: A Minimal Solution for Registration of 3D Points to 3D Planes. [[PUB](https://doi.org/10.1007/978-3-642-15555-0_32)]
- Real-Time Spherical Mosaicing Using Whole Image Alignment. [[PUB](https://doi.org/10.1007/978-3-642-15558-1_6)]
- TriangleFlow: Optical Flow with Triangulation-Based Higher-Order Likelihoods. [[PUB](https://doi.org/10.1007/978-3-642-15558-1_20)] [**`oth.`**]

### TPAMI
- Automatic Range Image Registration in the Markov Chain. [[PUB](https://doi.org/10.1109/TPAMI.2008.280)]
- Correction of Spatially Varying Image and Video Motion Blur Using a Hybrid Camera. [[PUB](https://doi.org/10.1109/TPAMI.2009.97)]
- Direct Estimation of Nonrigid Registrations with Image-Based Self-Occlusion Reasoning. [[PUB](https://doi.org/10.1109/TPAMI.2008.265)]
- Point Set Registration via Particle Filtering and Stochastic Dynamics. [[PUB](https://doi.org/10.1109/TPAMI.2009.142)] [**`pc.`**]
- Point Set Registration: Coherent Point Drift. [[PUB](https://doi.org/10.1109/TPAMI.2010.46)]
- Robust FFT-Based Scale-Invariant Image Registration with Image Gradients. [[PUB](https://doi.org/10.1109/TPAMI.2010.107)]

### IJCV
- Group-Wise Point-Set Registration Using a Novel CDF-Based Havrda-Charvát Divergence. [[PUB](https://doi.org/10.1007/s11263-009-0261-x)]
- Hierarchical Shape Segmentation and Registration via Topological Features of Laplace-Beltrami Eigenfunctions. [[PUB](https://doi.org/10.1007/s11263-009-0278-1)]
- Image Comparison by Compound Disjoint Information with Applications to Perceptual Visual Quality Assessment, Image Registration and Tracking. [[PUB](https://doi.org/10.1007/s11263-010-0316-z)]
- Learning to Match: Deriving Optimal Template-Matching Algorithms from Probabilistic Image Models. [[PUB](https://doi.org/10.1007/s11263-009-0258-5)]
- Markerless Motion Capture through Visual Hull, Articulated ICP and Subject Specific Model Generation. [[PUB](https://doi.org/10.1007/s11263-009-0284-3)] [**`pc.`**]
- PANORAMA: A 3D Shape Descriptor Based on Panoramic Views for Unsupervised 3D Object Retrieval. [[PUB](https://doi.org/10.1007/s11263-009-0281-6)] [**`oth.`**]

### TMI
- A Coupled Global Registration and Segmentation Framework With Application to Magnetic Resonance Prostate Imagery. [[PUB](https://doi.org/10.1109/TMI.2010.2052065)]
- A Registration-Based Propagation Framework for Automatic Whole Heart Segmentation of Cardiac MRI. [[PUB](https://doi.org/10.1109/TMI.2010.2047112)] [**`medi.`**]
- Automatic 3-D Breath-Hold Related Motion Correction of Dynamic Multislice MRI. [[PUB](https://doi.org/10.1109/TMI.2009.2039145)] [**`medi.`**]
- Automatic Parameter Selection for Multimodal Image Registration. [[PUB](https://doi.org/10.1109/TMI.2010.2041358)] [**`medi.`**]
- Co-registration of White Matter Tractographies by Adaptive-Mean-Shift and Gaussian Mixture Modeling. [[PUB](https://doi.org/10.1109/TMI.2009.2029097)] [**`medi.`**]
- elastix: A Toolbox for Intensity-Based Medical Image Registration. [[PUB](https://doi.org/10.1109/TMI.2009.2035616)] [**`medi.`**]
- Estimation of Optimal Fiducial Target Registration Error in the Presence of Heteroscedastic Noise. [[PUB](https://doi.org/10.1109/TMI.2009.2034296)] [**`medi.`**]
- Exploiting Quasiperiodicity in Motion Correction of Free-Breathing Myocardial Perfusion MRI. [[PUB](https://doi.org/10.1109/TMI.2010.2049270)] [**`medi.`**]
- F-TIMER: Fast Tensor Image Morphing for Elastic Registration. [[PUB](https://doi.org/10.1109/TMI.2010.2043680)]
- Feature Based Nonrigid Brain MR Image Registration With Symmetric Alpha Stable Filters. [[PUB](https://doi.org/10.1109/TMI.2009.2028078)]
- Intensity-Based Image Registration by Minimizing Residual Complexity. [[PUB](https://doi.org/10.1109/TMI.2010.2053043)] [**`medi.`**]
- Intersection Based Motion Correction of Multislice MRI for 3-D in Utero Fetal Brain Image Formation. [[PUB](https://doi.org/10.1109/TMI.2009.2030679)]
- Learning Task-Optimal Registration Cost Functions for Localizing Cytoarchitecture and Function in the Cerebral Cortex. [[PUB](https://doi.org/10.1109/TMI.2010.2049497)] [**`medi.`**]
- Nonrigid Image Registration Using Conditional Mutual Information. [[PUB](https://doi.org/10.1109/TMI.2009.2021843)] [**`medi.`**]
- Optical-Flow-Based B-Mode Elastography: Application in the Hypertensive Rat Carotid. [[PUB](https://doi.org/10.1109/TMI.2009.2038694)]
- Registration of 4D Cardiac CT Sequences Under Trajectory Constraints With Multichannel Diffeomorphic Demons. [[PUB](https://doi.org/10.1109/TMI.2009.2038908)]
- Spherical Demons: Fast Diffeomorphic Landmark-Free Surface Registration. [[PUB](https://doi.org/10.1109/TMI.2009.2030797)]
- The Edge-Driven Dual-Bootstrap Iterative Closest Point Algorithm for Registration of Multimodal Fluorescein Angiogram Sequence. [[PUB](https://doi.org/10.1109/TMI.2009.2030324)]
- Understanding the Effect of Bias in Fiducial Localization Error on Point-Based Rigid-Body Registration. [[PUB](https://doi.org/10.1109/TMI.2010.2051559)]

### MIA
- A classifying registration technique for the estimation of enhancement curves of DCE-CT scan sequences. [[PUB](https://doi.org/10.1016/j.media.2009.12.002)] [**`medi.`**]
- A fast and robust patient specific Finite Element mesh registration technique: Application to 60 clinical cases. [[PUB](https://doi.org/10.1016/j.media.2010.02.003)]
- Corrigendum to &quot;Constrained non-rigid registration for use in image-guided adaptive radiotherapy&quot; [Medical Image Analysis 13 (2009) 809-817]. [[PUB](https://doi.org/10.1016/j.media.2009.09.003)] [**`medi.`**]
- CPOL: Complex phase order likelihood as a similarity measure for MR-CT registration. [[PUB](https://doi.org/10.1016/j.media.2009.10.002)] [**`medi.`**]
- GRAM: A framework for geodesic registration on anatomical manifolds. [[PUB](https://doi.org/10.1016/j.media.2010.06.001)]
- Linear intensity-based image registration by Markov random fields and discrete optimization. [[PUB](https://doi.org/10.1016/j.media.2010.04.003)]
- Location registration and recognition (LRR) for serial analysis of nodules in lung CT scans. [[PUB](https://doi.org/10.1016/j.media.2010.02.006)] [**`medi.`**]
- Objective and expert-independent validation of retinal image registration algorithms by a projective imaging distortion model. [[PUB](https://doi.org/10.1016/j.media.2010.04.001)]
- Parallax-free intra-operative X-ray image stitching. [[PUB](https://doi.org/10.1016/j.media.2010.05.007)]
- Respiratory motion correction for image-guided cardiac interventions using 3-D echocardiography. [[PUB](https://doi.org/10.1016/j.media.2009.09.004)] [**`medi.`**]

### MICCAI
- 3D Ultrasound to Stereoscopic Camera Registration through an Air-Tissue Boundary. [[PUB](https://doi.org/10.1007/978-3-642-15745-5_77)] [**`medi.`**]
- A Generalized Learning Based Framework for Fast Brain Image Registration. [[PUB](https://doi.org/10.1007/978-3-642-15745-5_38)] [**`medi.`**]
- A Parameterization of Deformation Fields for Diffeomorphic Image Registration and Its Application to Myocardial Delineation. [[PUB](https://doi.org/10.1007/978-3-642-15705-9_42)]
- Accounting for Anisotropic Noise in Fine Registration of Time-of-Flight Range Data with High-Resolution Surface Data. [[PUB](https://doi.org/10.1007/978-3-642-15705-9_31)] [**`medi.`**]
- An Efficient EM-ICP Algorithm for Symmetric Consistent Non-linear Registration of Point Sets. [[PUB](https://doi.org/10.1007/978-3-642-15745-5_73)]
- Automatic Learning Sparse Correspondences for Initialising Groupwise Registration. [[PUB](https://doi.org/10.1007/978-3-642-15745-5_78)] [**`medi.`**]
- C-arm Pose Estimation in Prostate Brachytherapy by Registration to Ultrasound. [[PUB](https://doi.org/10.1007/978-3-642-15711-0_39)] [**`medi.`**]
- Combined Model-Based Segmentation and Elastic Registration for Accurate Quantification of the Aortic Arch. [[PUB](https://doi.org/10.1007/978-3-642-15705-9_54)] [**`medi.`**]
- Construction of Neuroanatomical Shape Complex Atlas from 3D Brain MRI. [[PUB](https://doi.org/10.1007/978-3-642-15711-0_9)] [**`medi.`**]
- Construction of Patient Specific Atlases from Locally Most Similar Anatomical Pieces. [[PUB](https://doi.org/10.1007/978-3-642-15711-0_20)] [**`medi.`**]
- Correspondences Search for Surface-Based Intra-Operative Registration. [[PUB](https://doi.org/10.1007/978-3-642-15745-5_81)] [**`medi.`**]
- Cortical Sulcal Atlas Construction Using a Diffeomorphic Mapping Approach. [[PUB](https://doi.org/10.1007/978-3-642-15705-9_44)]
- Coupled Registration-Segmentation: Application to Femur Analysis with Intra-subject Multiple Levels of Detail MRI Data. [[PUB](https://doi.org/10.1007/978-3-642-15745-5_69)] [**`medi.`**]
- Cross-Visit Tumor Sub-segmentation and Registration with Outlier Rejection for Dynamic Contrast-Enhanced MRI Time Series Data. [[PUB](https://doi.org/10.1007/978-3-642-15711-0_16)]
- Evaluation of Inter-session 3D-TRUS to 3D-TRUS Image Registration for Repeat Prostate Biopsies. [[PUB](https://doi.org/10.1007/978-3-642-15745-5_3)] [**`medi.`**]
- Generalization of Deformable Registration in Riemannian Sobolev Spaces. [[PUB](https://doi.org/10.1007/978-3-642-15745-5_72)] [**`medi.`**]
- Group-Wise Diffeomorphic Diffusion Tensor Image Registration. [[PUB](https://doi.org/10.1007/978-3-642-15705-9_73)] [**`medi.`**]
- Groupwise Registration by Hierarchical Anatomical Correspondence Detection. [[PUB](https://doi.org/10.1007/978-3-642-15745-5_84)] [**`medi.`**]
- Groupwise Registration with Sharp Mean. [[PUB](https://doi.org/10.1007/978-3-642-15745-5_70)] [**`medi.`**]
- Hierarchical Multimodal Image Registration Based on Adaptive Local Mutual Information. [[PUB](https://doi.org/10.1007/978-3-642-15745-5_79)] [**`medi.`**]
- Image Registration Driven by Combined Probabilistic and Geometric Descriptors. [[PUB](https://doi.org/10.1007/978-3-642-15745-5_74)]
- Integrated Segmentation and Nonrigid Registration for Application in Prostate Image-Guided Radiotherapy. [[PUB](https://doi.org/10.1007/978-3-642-15705-9_7)] [**`medi.`**]
- Intra-Patient Supine-Prone Colon Registration in CT Colonography Using Shape Spectrum. [[PUB](https://doi.org/10.1007/978-3-642-15705-9_41)] [**`medi.`**]
- Joint Registration and Segmentation of Dynamic Cardiac Perfusion Images Using MRFs. [[PUB](https://doi.org/10.1007/978-3-642-15705-9_60)] [**`medi.`**]
- Lung Lobar Slippage Assessed with the Aid of Image Registration. [[PUB](https://doi.org/10.1007/978-3-642-15745-5_71)] [**`medi.`**]
- Model-Based Multi-view Fusion of Cinematic Flow and Optical Imaging. [[PUB](https://doi.org/10.1007/978-3-642-15745-5_82)] [**`medi.`**]
- Motion Artifact Correction of Multi-Photon Imaging of Awake Mice Models Using Speed Embedded HMM. [[PUB](https://doi.org/10.1007/978-3-642-15711-0_59)] [**`medi.`**]
- Non-rigid Registration with Missing Correspondences in Preoperative and Postresection Brain Images. [[PUB](https://doi.org/10.1007/978-3-642-15705-9_45)] [**`medi.`**]
- Real-Time Respiratory Motion Correction for Cardiac Electrophysiology Procedures Using Image-Based Coronary Sinus Catheter Tracking. [[PUB](https://doi.org/10.1007/978-3-642-15705-9_48)] [**`medi.`**]
- Recursive Green&apos;s Function Registration. [[PUB](https://doi.org/10.1007/978-3-642-15745-5_67)] [**`medi.`**]
- Registration of a Statistical Shape Model of the Lumbar Spine to 3D Ultrasound Images. [[PUB](https://doi.org/10.1007/978-3-642-15745-5_9)] [**`medi.`**]
- Registration of Longitudinal Image Sequences with Implicit Template and Spatial-Temporal Heuristics. [[PUB](https://doi.org/10.1007/978-3-642-15745-5_76)] [**`medi.`**]
- Segmentation Subject to Stitching Constraints: Finding Many Small Structures in a Large Image. [[PUB](https://doi.org/10.1007/978-3-642-15705-9_15)]
- Shape-Based Diffeomorphic Registration on Hippocampal Surfaces Using Beltrami Holomorphic Flow. [[PUB](https://doi.org/10.1007/978-3-642-15745-5_40)] [**`medi.`**]
- Simultaneous Fine and Coarse Diffeomorphic Registration: Application to Atrophy Measurement in Alzheimer&apos;s Disease. [[PUB](https://doi.org/10.1007/978-3-642-15745-5_75)] [**`medi.`**]
- Simultaneous Geometric - Iconic Registration. [[PUB](https://doi.org/10.1007/978-3-642-15745-5_83)] [**`medi.`**]
- Summarizing and Visualizing Uncertainty in Non-rigid Registration. [[PUB](https://doi.org/10.1007/978-3-642-15745-5_68)]

### MM
- 3D ancient mosaics. [[PUB](https://doi.org/10.1145/1873951.1874289)]

### TCAD
- An Automatic Optical Simulation-Based Lithography Hotspot Fix Flow for Post-Route Optimization. [[PUB](https://doi.org/10.1109/TCAD.2010.2043756)] [**`rs.`**]

### TPDS
- An Analytical Approach to Optimizing Parallel Image Registration/Retrieval. [[PUB](https://doi.org/10.1109/TPDS.2009.164)]

## 2009

### CVPR
- A robust approach for automatic registration of aerial images with untextured aerial LiDAR data. [[PUB](https://doi.org/10.1109/CVPR.2009.5206600)]
- An efficient stochastic approach to groupwise non-rigid image registration. [[PUB](https://doi.org/10.1109/CVPR.2009.5206516)] [**`medi.`**]
- Automatic registration of LIDAR and optical images of urban scenes. [[PUB](https://doi.org/10.1109/CVPR.2009.5206539)]
- Histograms of oriented optical flow and Binet-Cauchy kernels on nonlinear dynamical systems for the recognition of human actions. [[PUB](https://doi.org/10.1109/CVPR.2009.5206821)] [**`oth.`**]
- Image registration by minimization of residual complexity. [[PUB](https://doi.org/10.1109/CVPR.2009.5206571)]
- Isometric registration of ambiguous and partial data. [[PUB](https://doi.org/10.1109/CVPR.2009.5206775)]
- Joint and implicit registration for face recognition. [[PUB](https://doi.org/10.1109/CVPR.2009.5206607)]
- Large displacement optical flow. [[PUB](https://doi.org/10.1109/CVPR.2009.5206697)] [**`oth.`**]
- Learning general optical flow subspaces for egomotion estimation and detection of motion anomalies. [[PUB](https://doi.org/10.1109/CVPR.2009.5206538)] [**`oth.`**]
- Learning similarity measure for multi-modal 3D image registration. [[PUB](https://doi.org/10.1109/CVPR.2009.5206840)]
- Linear spatial pyramid matching using sparse coding for image classification. [[PUB](https://doi.org/10.1109/CVPR.2009.5206757)]
- Nonrigid registration combining global and local statistics. [[PUB](https://doi.org/10.1109/CVPR.2009.5206637)] [**`medi.`**]
- Optimization of landmark selection for cortical surface registration. [[PUB](https://doi.org/10.1109/CVPR.2009.5206560)]
- Shape comparison using perturbing shape registration. [[PUB](https://doi.org/10.1109/CVPR.2009.5206598)] [**`medi.`**]
- Shape evolution for rigid and nonrigid shape registration and recovery. [[PUB](https://doi.org/10.1109/CVPR.2009.5206854)]
- Similarity metrics and efficient optimization for simultaneous registration. [[PUB](https://doi.org/10.1109/CVPR.2009.5206694)]
- Towards a practical face recognition system: Robust registration and illumination by sparse representation. [[PUB](https://doi.org/10.1109/CVPR.2009.5206654)]
- Wavelet energy map: A robust support for multi-modal registration of medical images. [[PUB](https://doi.org/10.1109/CVPR.2009.5206528)] [**`medi.`**]

### ICCV
- An algebraic approach to affine registration of point sets. [[PUB](https://doi.org/10.1109/ICCV.2009.5459309)]
- Coarse registration of 3D surface triangulations based on moment invariants with applications to object alignment and identification. [[PUB](https://doi.org/10.1109/ICCV.2009.5459321)]
- Deformation invariant image matching by spectrally controlled diffeomorphic alignment. [[PUB](https://doi.org/10.1109/ICCV.2009.5459315)] [**`oth.`**]
- Large displacement optical flow computation withoutwarping. [[PUB](https://doi.org/10.1109/ICCV.2009.5459364)] [**`oth.`**]
- Optical flow estimation on coarse-to-fine region-trees using discrete optimization. [[PUB](https://doi.org/10.1109/ICCV.2009.5459253)]
- Robust dynamical model for simultaneous registration and segmentation in a variational framework: A Bayesian approach. [[PUB](https://doi.org/10.1109/ICCV.2009.5459170)] [**`oth.`**]
- Wide-baseline image matching using Line Signatures. [[PUB](https://doi.org/10.1109/ICCV.2009.5459316)] [**`oth.`**]

### TPAMI
- AnAdaptable-Multilayer Fractional Fourier Transform Approach for Image Registration. [[PUB](https://doi.org/10.1109/TPAMI.2008.83)]
- Branch-and-Bound Methods for Euclidean Registration Problems. [[PUB](https://doi.org/10.1109/TPAMI.2008.131)] [**`pc.`**]
- Evaluation of Stereo Matching Costs on Images with Radiometric Differences. [[PUB](https://doi.org/10.1109/TPAMI.2008.221)] [**`oth.`**]
- Probability Density Estimation Using Isocontours and Isosurfaces: Applications to Information-Theoretic Image Registration. [[PUB](https://doi.org/10.1109/TPAMI.2008.97)]
- Registration with Uncertainties and Statistical Modeling of Shapes with Variable Metric Kernels. [[PUB](https://doi.org/10.1109/TPAMI.2008.36)] [**`medi.`**]
- Signature Detection and Matching for Document Image Retrieval. [[PUB](https://doi.org/10.1109/TPAMI.2008.237)] [**`dep.`**]

### IJCV
- Adaptive Stochastic Gradient Descent Optimisation for Image Registration. [[PUB](https://doi.org/10.1007/s11263-008-0168-y)] [**`medi.`**]
- Consistency Clustering: A Robust Algorithm for Group-wise Registration, Segmentation and Automatic Atlas Construction in Diffusion MRI. [[PUB](https://doi.org/10.1007/s11263-009-0217-1)]
- Foreground Focus: Unsupervised Learning from Partially Matching Images. [[PUB](https://doi.org/10.1007/s11263-009-0252-y)] [**`dep.`**]
- Registration of Anatomical Images Using Paths of Diffeomorphisms Parameterized with Stationary Vector Field Flows. [[PUB](https://doi.org/10.1007/s11263-009-0219-z)] [**`medi.`**]
- Replicator Dynamics in the Iterative Process for Accurate Range Image Matching. [[PUB](https://doi.org/10.1007/s11263-009-0210-8)]

### TMI
- A Stochastic Approach to Estimate the UncertaintyInvolved in B-Spline Image Registration. [[PUB](https://doi.org/10.1109/TMI.2009.2021063)] [**`medi.`**]
- Accelerated Nonrigid Intensity-Based Image Registration Using Importance Sampling. [[PUB](https://doi.org/10.1109/TMI.2009.2013136)]
- Combined Volumetric and Surface Registration. [[PUB](https://doi.org/10.1109/TMI.2008.2004426)]
- Constrained Registration of the Wrist Joint. [[PUB](https://doi.org/10.1109/TMI.2009.2021432)]
- Deformable 2D-3D Registration of Vascular Structures in a One View Scenario. [[PUB](https://doi.org/10.1109/TMI.2008.2011519)]
- Distribution of Fiducial Registration Error in Rigid-Body Point-Based Registration. [[PUB](https://doi.org/10.1109/TMI.2009.2024208)]
- Distribution of Target Registration Error for Anisotropic and Inhomogeneous Fiducial Localization Error. [[PUB](https://doi.org/10.1109/TMI.2009.2020751)]
- DT-REFinD: Diffusion Tensor Registration With Exact Finite-Strain Differential. [[PUB](https://doi.org/10.1109/TMI.2009.2025654)] [**`medi.`**]
- Dynamic 2D Ultrasound and 3D CT Image Registration of the Beating Heart. [[PUB](https://doi.org/10.1109/TMI.2008.2011557)] [**`medi.`**]
- K -Space and Image-Space Combination for Motion-Induced Phase-Error Correction in Self-Navigated Multicoil Multishot DWI. [[PUB](https://doi.org/10.1109/TMI.2009.2023212)] [**`medi.`**]
- Nonrigid Registration of Joint Histograms for Intensity Standardization in Magnetic Resonance Imaging. [[PUB](https://doi.org/10.1109/TMI.2008.2004429)] [**`medi.`**]
- Rapid Dynamic Image Registration of the Beating Heart for Diagnosis and Surgical Navigation. [[PUB](https://doi.org/10.1109/TMI.2009.2024684)]
- Real-Time Estimation of FLE Statistics for 3-D Tracking With Point-Based Registration. [[PUB](https://doi.org/10.1109/TMI.2009.2016336)]
- Registration of Cervical MRI Using Multifeature Mutual Information. [[PUB](https://doi.org/10.1109/TMI.2009.2016560)] [**`medi.`**]
- Unified Bundling and Registration of Brain White Matter Fibers. [[PUB](https://doi.org/10.1109/TMI.2009.2016337)]

### MIA
- 3D nonrigid registration via optimal mass transport on the GPU. [[PUB](https://doi.org/10.1016/j.media.2008.10.008)] [**`medi.`**]
- A subject-specific technique for respiratory motion correction in image-guided cardiac catheterisation procedures. [[PUB](https://doi.org/10.1016/j.media.2009.01.003)] [**`medi.`**]
- Calculation of the confidence intervals for transformation parameters in the registration of medical images. [[PUB](https://doi.org/10.1016/j.media.2008.09.002)] [**`medi.`**]
- Comparing registration methods for mapping brain change using tensor-based morphometry. [[PUB](https://doi.org/10.1016/j.media.2009.06.002)] [**`medi.`**]
- Constrained non-rigid registration for use in image-guided adaptive radiotherapy. [[PUB](https://doi.org/10.1016/j.media.2009.07.004)] [**`medi.`**]
- Depth potential function for folding pattern representation, registration and analysis. [[PUB](https://doi.org/10.1016/j.media.2008.09.001)]
- Selective image similarity measure for bronchoscope tracking based on image registration. [[PUB](https://doi.org/10.1016/j.media.2009.06.001)]
- Strain measurement in the left ventricle during systole with deformable image registration. [[PUB](https://doi.org/10.1016/j.media.2008.07.004)]

### MICCAI
- 3D Meshless Prostate Segmentation and Registration in Image Guided Radiotherapy. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_6)] [**`medi.`**]
- A Combined Surface And VOlumetric Registration (SAVOR) Framework to Study Cortical Biomarkers and Volumetric Imaging Data. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_88)] [**`medi.`**]
- A Conditional Random Field Approach for Coupling Local Registration with Robust Tissue and Structure Segmentation. [[PUB](https://doi.org/10.1007/978-3-642-04271-3_66)] [**`medi.`**]
- A Demons Algorithm for Image Registration with Locally Adaptive Regularization. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_71)] [**`medi.`**]
- A General PDE-Framework for Registration of Contrast Enhanced Images. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_100)] [**`medi.`**]
- A Log-Euclidean Polyaffine Registration for Articulated Structures in Medical Images. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_20)] [**`medi.`**]
- A Meta Registration Framework for Lesion Matching. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_72)] [**`medi.`**]
- A Non-rigid Registration Method for Serial microCT Mouse Hindlimb Images. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_85)] [**`medi.`**]
- A Novel Intensity Similarity Metric with Soft Spatial Constraint for a Deformable Image Registration Problem in Radiation Therapy. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_102)] [**`medi.`**]
- A Novel Method for Registration of US/MR of the Liver Based on the Analysis of US Dynamics. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_95)] [**`medi.`**]
- A Robust Solution to Multi-modal Image Registration by Combining Mutual Information with Multi-scale Derivatives. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_76)] [**`medi.`**]
- Accelerating Feature Based Registration Using the Johnson-Lindenstrauss Lemma. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_78)] [**`medi.`**]
- Asymmetric Image-Template Registration. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_70)] [**`medi.`**]
- Attribute Vector Guided Groupwise Registration. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_81)] [**`medi.`**]
- Automatic Robust Medical Image Registration Using a New Democratic Vector Optimization Approach with Multiple Measures. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_73)] [**`medi.`**]
- Biomechanically Constrained Groupwise US to CT Registration of the Lumbar Spine. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_99)] [**`medi.`**]
- Closed-Form Jensen-Renyi Divergence for Mixture of Gaussians and Applications to Group-Wise Shape Registration. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_80)] [**`medi.`**]
- Combining Multiple True 3D Ultrasound Image Volumes through Re-registration and Rasterization. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_98)] [**`medi.`**]
- Combining Registration and Minimum Surfaces for the Segmentation of the Left Ventricle in Cardiac Cine MR Images. [[PUB](https://doi.org/10.1007/978-3-642-04271-3_110)] [**`medi.`**]
- Correcting Motion Artifacts in Retinal Spectral Domain Optical Coherence Tomography via Image Registration. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_13)] [**`medi.`**]
- Diffusion Tensor Field Registration in the Presence of Uncertainty. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_23)] [**`medi.`**]
- DISCO: A Coherent Diffeomorphic Framework for Brain Registration under Exhaustive Sulcal Constraints. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_90)] [**`medi.`**]
- Efficient Large Deformation Registration via Geodesics on a Learned Manifold of Images. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_84)]
- Evaluation of 4D-CT Lung Registration. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_92)] [**`medi.`**]
- Evaluation of Lobar Biomechanics during Respiration Using Image Registration. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_91)] [**`medi.`**]
- Fast Tensor Image Morphing for Elastic Registration. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_89)]
- Genetics of Anisotropy Asymmetry: Registration and Sample Size Effects. [[PUB](https://doi.org/10.1007/978-3-642-04271-3_61)] [**`medi.`**]
- Graphical Models and Deformable Diffeomorphic Population Registration Using Global and Local Metrics. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_83)] [**`medi.`**]
- Groupwise Registration and Atlas Construction of 4th-Order Tensor Fields Using the R +  Riemannian Metric. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_79)] [**`medi.`**]
- Hybrid Spline-Based Multimodal Registration Using Local Measures for Joint Entropy and Mutual Information. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_75)] [**`medi.`**]
- Intra-operative Multimodal Non-rigid Registration of the Liver for Navigated Tumor Ablation. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_103)] [**`medi.`**]
- Methods for Tractography-Driven Surface Registration of Brain Structures. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_87)]
- MR to Ultrasound Image Registration for Guiding Prostate Biopsy and Interventions. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_97)] [**`medi.`**]
- Multi-modal Registration Based Ultrasound Mosaicing. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_94)] [**`medi.`**]
- Multimodal Image Registration by Information Fusion at Feature Level. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_77)] [**`medi.`**]
- Non-rigid Image Registration with Uniform Gradient Spherical Patterns. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_86)] [**`medi.`**]
- Non-rigid Registration of High Angular Resolution Diffusion Images Represented by Gaussian Mixture Fields. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_24)] [**`medi.`**]
- Nonrigid Registration of Myocardial Perfusion MRI Using Pseudo Ground Truth. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_21)] [**`medi.`**]
- Parallax-Free Long Bone X-ray Image Stitching. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_22)]
- Robust Atlas-Based Brain Segmentation Using Multi-structure Confidence-Weighted Registration. [[PUB](https://doi.org/10.1007/978-3-642-04271-3_67)] [**`medi.`**]
- Setting Priors and Enforcing Constraints on Matches for Nonlinear Registration of Meshes. [[PUB](https://doi.org/10.1007/978-3-642-04271-3_22)] [**`medi.`**]
- Slipping Objects in Image Registration: Improved Motion Field Estimation with Direction-Dependent Regularization. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_93)] [**`medi.`**]
- Statistical Regularization of Deformation Fields for Atlas-Based Segmentation of Bone Scintigraphy Images. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_82)]
- Statistically Deformable 2D/3D Registration for Accurate Determination of Post-operative Cup Orientation from Single Standard X-ray Radiograph. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_101)]
- Task-Optimal Registration Cost Functions. [[PUB](https://doi.org/10.1007/978-3-642-04268-3_74)] [**`medi.`**]

### IPMI
- A Framework for Brain Registration via Simultaneous Surface and Volume Flow. [[PUB](https://doi.org/10.1007/978-3-642-02498-6_48)] [**`medi.`**]
- A New Information-Theoretic Measure to Control the Robustness-Sensitivity Trade-Off for DMFFD Point-Set Registration. [[PUB](https://doi.org/10.1007/978-3-642-02498-6_18)] [**`medi.`**]
- A Non-rigid Registration Framework That Accommodates Resection and Retraction. [[PUB](https://doi.org/10.1007/978-3-642-02498-6_37)]
- Bayesian Registration via Local Image Regions: Information, Selection and Marginalization. [[PUB](https://doi.org/10.1007/978-3-642-02498-6_36)] [**`medi.`**]
- Dense Registration with Deformation Priors. [[PUB](https://doi.org/10.1007/978-3-642-02498-6_45)] [**`medi.`**]
- Diffusion MRI Registration Using Orientation Distribution Functions. [[PUB](https://doi.org/10.1007/978-3-642-02498-6_52)] [**`medi.`**]
- Image-to-Physical Registration for Image-Guided Interventions Using 3-D Ultrasound and an Ultrasound Imaging Model. [[PUB](https://doi.org/10.1007/978-3-642-02498-6_16)] [**`medi.`**]
- Non-rigid Image Registration with Uniform Spherical Structure Patterns. [[PUB](https://doi.org/10.1007/978-3-642-02498-6_14)] [**`medi.`**]
- Simultaneous Consideration of Spatial Deformation and Tensor Orientation in Diffusion Tensor Image Registration Using Local Fast Marching Patterns. [[PUB](https://doi.org/10.1007/978-3-642-02498-6_6)] [**`medi.`**]
- Unifying Encoding of Spatial Information in Mutual Information for Nonrigid Registration. [[PUB](https://doi.org/10.1007/978-3-642-02498-6_41)] [**`medi.`**]

### MM
- Stitching videos streamed by mobile phones in real-time. [[PUB](https://doi.org/10.1145/1631272.1631493)]

### ICRA
- Fast point feature histograms (FPFH) for 3D registration. [[PUB](https://www.cvl.iis.u-tokyo.ac.jp/class2016/2016w/papers/6.3DdataProcessing/Rusu_FPFH_ICRA2009.pdf)]

### RSS
- Generalized-ICP. [[PUB](http://www.robots.ox.ac.uk/~avsegal/resources/papers/Generalized_ICP.pdf)]

### WWW
- Detecting image spam using local invariant features and pyramid match kernel. [[PUB](https://doi.org/10.1145/1526709.1526921)]

## 2008

### CVPR
- 3D-2D spatiotemporal registration for sports motion analysis. [[PUB](https://doi.org/10.1109/CVPR.2008.4587528)]
- A polynomial-time bound for matching and registration with outliers. [[PUB](https://doi.org/10.1109/CVPR.2008.4587757)] [**`pc.`**]
- A statistical deformation prior for non-rigid image and shape registration. [[PUB](https://doi.org/10.1109/CVPR.2008.4587394)] [**`medi.`**]
- A three-point minimal solution for panoramic stitching with lens distortion. [[PUB](https://doi.org/10.1109/CVPR.2008.4587686)]
- Accurate and robust registration for in-hand modeling. [[PUB](https://doi.org/10.1109/CVPR.2008.4587832)] [**`pc.`**]
- Adaptive parametrization of multivariate B-splines for image registration. [[PUB](https://doi.org/10.1109/CVPR.2008.4587760)]
- Adaptive region intensity based rigid ultrasound and CT image registration. [[PUB](https://doi.org/10.1109/CVPR.2008.4587748)] [**`medi.`**]
- Application and evaluation of spatiotemporal enhancement of live aerial video using temporally local mosaics. [[PUB](https://doi.org/10.1109/CVPR.2008.4587823)] [**`oth.`**]
- Articulated shape matching using Laplacian eigenfunctions and unsupervised point registration. [[PUB](https://doi.org/10.1109/CVPR.2008.4587538)]
- Automatic non-rigid registration of 3D dynamic data for facial expression synthesis and transfer. [[PUB](https://doi.org/10.1109/CVPR.2008.4587791)] [**`pc.`**]
- Automatic registration of aerial imagery with untextured 3D LiDAR models. [[PUB](https://doi.org/10.1109/CVPR.2008.4587661)]
- Enforcing stochastic inverse consistency in non-rigid image registration and matching. [[PUB](https://doi.org/10.1109/CVPR.2008.4587400)] [**`oth.`**]
- FusionFlow: Discrete-continuous optimization for optical flow estimation. [[PUB](https://doi.org/10.1109/CVPR.2008.4587751)] [**`oth.`**]
- Global image registration based on learning the prior appearance model. [[PUB](https://doi.org/10.1109/CVPR.2008.4587744)]
- Learning based coarse-to-fine image registration. [[PUB](https://doi.org/10.1109/CVPR.2008.4587396)] [**`medi.`**]
- Local grouping for optical flow. [[PUB](https://doi.org/10.1109/CVPR.2008.4587536)]
- Matching images under unstable segmentations. [[PUB](https://doi.org/10.1109/CVPR.2008.4587759)]
- Matching non-rigidly deformable shapes across images: A globally optimal solution. [[PUB](https://doi.org/10.1109/CVPR.2008.4587444)]
- Near duplicate image identification with patially Aligned Pyramid Matching. [[PUB](https://doi.org/10.1109/CVPR.2008.4587720)] [**`data.`**]
- On errors-in-variables regression with arbitrary covariance and its application to optical flow estimation. [[PUB](https://doi.org/10.1109/CVPR.2008.4587571)] [**`oth.`**]
- Optical flow estimation using Fourier Mellin Transform. [[PUB](https://doi.org/10.1109/CVPR.2008.4587553)] [**`oth.`**]
- Optical flow estimation with uncertainties through dynamic MRFs. [[PUB](https://doi.org/10.1109/CVPR.2008.4587562)] [**`oth.`**]
- Optimised KD-trees for fast image descriptor matching. [[PUB](https://doi.org/10.1109/CVPR.2008.4587638)]
- Particle filtering for registration of 2D and 3D point sets with stochastic dynamics. [[PUB](https://doi.org/10.1109/CVPR.2008.4587794)] [**`pc.`**]
- Probabilistic image registration and anomaly detection by nonlinear warping. [[PUB](https://doi.org/10.1109/CVPR.2008.4587743)]
- Relaxed matching kernels for robust image comparison. [[PUB](https://doi.org/10.1109/CVPR.2008.4587619)]
- Retinal image registration from 2D to 3D. [[PUB](https://doi.org/10.1109/CVPR.2008.4587705)]
- SMRFI: Shape matching via registration of vector-valued feature images. [[PUB](https://doi.org/10.1109/CVPR.2008.4587789)] [**`medi.`**]

### ECCV
- 3D Non-rigid Surface Matching and Registration Based on Holomorphic Differentials. [[PUB](https://doi.org/10.1007/978-3-540-88690-7_1)]
- A Segmentation Based Variational Model for Accurate Optical Flow Estimation. [[PUB](https://doi.org/10.1007/978-3-540-88682-2_51)] [**`oth.`**]
- A Statistical Confidence Measure for Optical Flows. [[PUB](https://doi.org/10.1007/978-3-540-88690-7_22)] [**`oth.`**]
- Closed-Form Solution to Non-rigid 3D Surface Registration. [[PUB](https://doi.org/10.1007/978-3-540-88693-8_43)] [**`pc.`**]
- Efficient NCC-Based Image Matching in Walsh-Hadamard Domain. [[PUB](https://doi.org/10.1007/978-3-540-88690-7_35)] [**`oth.`**]
- Grassmann Registration Manifolds for Face Recognition. [[PUB](https://doi.org/10.1007/978-3-540-88688-4_4)]
- Learning for Optical Flow Using Stochastic Optimization. [[PUB](https://doi.org/10.1007/978-3-540-88688-4_28)] [**`oth.`**]
- Learning Optical Flow. [[PUB](https://doi.org/10.1007/978-3-540-88690-7_7)] [**`oth.`**]
- Nonrigid Image Registration Using DynamicHigher-Order MRF Model. [[PUB](https://doi.org/10.1007/978-3-540-88682-2_29)]
- Scale-Dependent/Invariant Local 3D Shape Descriptors for Fully Automatic Registration of Multiple Sets of Range Images. [[PUB](https://doi.org/10.1007/978-3-540-88690-7_33)] [**`pc.`**]
- Simultaneous Detection and Registration for Ileo-Cecal Valve Detection in 3D CT Colonography. [[PUB](https://doi.org/10.1007/978-3-540-88693-8_34)] [**`medi.`**]
- Solving Image Registration Problems Using Interior Point Methods. [[PUB](https://doi.org/10.1007/978-3-540-88693-8_47)]

### TPAMI
- An Effective Approach for Iris Recognition Using Phase-Based Image Matching. [[PUB](https://doi.org/10.1109/TPAMI.2007.70833)]
- Correction to &quot;Gaussian Process Dynamical Models for Human Motion&quot;. [[PUB](https://doi.org/10.1109/TPAMI.2008.91)]
- Estimating the Joint Statistics of Images Using Nonparametric Windows with Application to Registration Using Mutual Information. [[PUB](https://doi.org/10.1109/TPAMI.2007.70832)] [**`oth.`**]
- Groupwise Geometric and Photometric Direct Image Registration. [[PUB](https://doi.org/10.1109/TPAMI.2008.22)]
- Image Stitching Using Structure Deformation. [[PUB](https://doi.org/10.1109/TPAMI.2007.70729)] [**`oth.`**]
- Maximum-Likelihood Registration of Range Images with Missing Data. [[PUB](https://doi.org/10.1109/TPAMI.2007.1130)] [**`pc.`**]
- Optical Flow and Advection on 2-Riemannian Manifolds: A Common Framework. [[PUB](https://doi.org/10.1109/TPAMI.2008.51)]
- Simultaneous Nonrigid Registration of Multiple Point Sets and Atlas Construction. [[PUB](https://doi.org/10.1109/TPAMI.2007.70829)]

### IJCV
- Fast Non-Rigid Surface Detection, Registration and Realistic Augmentation. [[PUB](https://doi.org/10.1007/s11263-006-0017-9)]
- FLIRT with Rigidity - Image Registration with a Local Non-rigidity Penalty. [[PUB](https://doi.org/10.1007/s11263-007-0079-3)]
- Integrating Automated Range Registration with Multiview Geometry for the Photorealistic Modeling of Large-Scale Scenes. [[PUB](https://doi.org/10.1007/s11263-007-0089-1)] [**`nat.`**]
- Over-Parameterized Variational Optical Flow. [[PUB](https://doi.org/10.1007/s11263-007-0051-2)] [**`oth.`**]
- Region-Based Hierarchical Image Matching. [[PUB](https://doi.org/10.1007/s11263-007-0077-5)] [**`oth.`**]
- Shape from Specular Reflection and Optical Flow. [[PUB](https://doi.org/10.1007/s11263-007-0123-3)] [**`oth.`**]

### TMI
- A &quot;Twisting and Bending&quot; Model-Based Nonrigid Image Registration Technique for 3-D Ultrasound Carotid Images. [[PUB](https://doi.org/10.1109/TMI.2008.918326)] [**`medi.`**]
- A Fast Nonrigid Image Registration With Constraints on the Jacobian Using Large Scale Constrained Optimization. [[PUB](https://doi.org/10.1109/TMI.2007.905820)] [**`medi.`**]
- A Geometry-Driven Optical Flow Warping for Spatial Normalization of Cortical Surfaces. [[PUB](https://doi.org/10.1109/TMI.2008.925080)]
- A New Method for Registration-Based Medical Image Interpolation. [[PUB](https://doi.org/10.1109/TMI.2007.907324)]
- A Review of Geometric Transformations for Nonrigid Body Registration. [[PUB](https://doi.org/10.1109/TMI.2007.904691)]
- A Statistical Model for Point-Based Target Registration Error With Anisotropic Fiducial Localizer Error. [[PUB](https://doi.org/10.1109/TMI.2007.908124)]
- Fluid Registration of Diffusion Tensor Images Using Information Theory. [[PUB](https://doi.org/10.1109/TMI.2007.907326)]
- Fully Automated Motion Correction in First-Pass Myocardial Perfusion MR Image Sequences. [[PUB](https://doi.org/10.1109/TMI.2008.928918)] [**`medi.`**]
- Optic Disc Detection From Normalized Digital Fundus Images by Means of a Vessels&apos; Direction Matched Filter. [[PUB](https://doi.org/10.1109/TMI.2007.900326)]
- ORBIT: A Multiresolution Framework for Deformable Registration of Brain Tumor Images. [[PUB](https://doi.org/10.1109/TMI.2008.916954)] [**`medi.`**]
- Respiratory Motion Correction in 3-D PET Data With Advanced Optical Flow Algorithms. [[PUB](https://doi.org/10.1109/TMI.2008.918321)]
- Robust Gradient-Based 3-D/2-D Registration of CT and MR to X-Ray Images. [[PUB](https://doi.org/10.1109/TMI.2008.923984)]
- Sparse Registration for Three-Dimensional Stress Echocardiography. [[PUB](https://doi.org/10.1109/TMI.2008.922685)] [**`medi.`**]
- Three-Dimensional Cardiac Strain Estimation Using Spatio-Temporal Elastic Registration of Ultrasound Images: A Feasibility Study. [[PUB](https://doi.org/10.1109/TMI.2008.2004420)] [**`medi.`**]

### MIA
- 2-D registration and 3-D shape inference of the retinal fundus from fluorescein images. [[PUB](https://doi.org/10.1016/j.media.2007.10.002)]
- A protocol for evaluation of similarity measures for non-rigid registration. [[PUB](https://doi.org/10.1016/j.media.2007.06.001)]
- An efficient locally affine framework for the smooth registration of anatomical structures. [[PUB](https://doi.org/10.1016/j.media.2008.01.002)] [**`medi.`**]
- Automatic CT-ultrasound registration for diagnostic imaging and image-guided intervention. [[PUB](https://doi.org/10.1016/j.media.2008.06.006)]
- Dense image registration through MRFs and efficient linear programming. [[PUB](https://doi.org/10.1016/j.media.2008.03.006)]
- Effects of registration regularization and atlas sharpness on segmentation accuracy. [[PUB](https://doi.org/10.1016/j.media.2008.06.005)] [**`medi.`**]
- Geometrical regularization of displacement fields for histological image registration. [[PUB](https://doi.org/10.1016/j.media.2007.06.007)]
- Instantiation and registration of statistical shape models of the femur and pelvis using 3D ultrasound imaging. [[PUB](https://doi.org/10.1016/j.media.2007.12.006)] [**`medi.`**]
- Maximum distance-gradient for robust image registration. [[PUB](https://doi.org/10.1016/j.media.2008.01.004)]
- Multimodal image registration using floating regressors in the joint intensity scatter plot. [[PUB](https://doi.org/10.1016/j.media.2007.12.002)] [**`medi.`**]
- Non-rigid registration of multi-modal images using both mutual information and cross-correlation. [[PUB](https://doi.org/10.1016/j.media.2007.06.005)]
- Registration of PE segment contour deformations in digital high-speed videos. [[PUB](https://doi.org/10.1016/j.media.2007.12.001)]
- Registration-based estimates of local lung tissue expansion compared to xenon CT measures of specific ventilation. [[PUB](https://doi.org/10.1016/j.media.2008.03.007)] [**`medi.`**]
- Symmetric diffeomorphic image registration with cross-correlation: Evaluating automated labeling of elderly and neurodegenerative brain. [[PUB](https://doi.org/10.1016/j.media.2007.06.004)] [**`medi.`**]
- The Third International Workshop on Biomedical Image Registration - WBIR 2006. [[PUB](https://doi.org/10.1016/j.media.2007.07.006)] [**`medi.`**]

### MICCAI
- 3D Surface Matching and Registration through Shape Images. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_6)] [**`medi.`**]
- A Comprehensive Segmentation, Registration, and Cancer Detection Scheme on 3 Tesla In VivoProstate DCE-MRI. [[PUB](https://doi.org/10.1007/978-3-540-85988-8_79)] [**`medi.`**]
- A Constrained Non-rigid Registration Algorithm for Use in Prostate Image-Guided Radiotherapy. [[PUB](https://doi.org/10.1007/978-3-540-85988-8_93)] [**`medi.`**]
- A Global Approach for Automatic Fibroscopic Video Mosaicing in Minimally Invasive Diagnosis. [[PUB](https://doi.org/10.1007/978-3-540-85988-8_101)] [**`medi.`**]
- A Maximal Mass Confinement Principle for Rigid and Locally Rigid Image Registration. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_127)] [**`medi.`**]
- A Nonrigid Image Registration Framework for Identification of Tissue Mechanical Parameters. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_112)] [**`medi.`**]
- A Tensor-Based Morphometry Study of Genetic Influences on Brain Structure Using a New Fluid Registration Method. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_110)] [**`medi.`**]
- A Theoretical Comparison of Different Target Registration Error Estimators. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_124)] [**`medi.`**]
- Adaptive Boundary Conditions for Physically Based Follow-Up Breast MR Image Registration. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_101)] [**`medi.`**]
- An Active Contour-Based Atlas Registration Model Applied to Automatic Subthalamic Nucleus Targeting on MRI: Method and Validation. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_118)] [**`medi.`**]
- An Atlas-Based Segmentation Propagation Framework Using Locally Affine Registration - Application to Automatic Whole Heart Segmentation. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_51)] [**`medi.`**]
- Anatomy-Preserving Nonlinear Registration of Deep Brain ROIs Using Confidence-Based Block-Matching. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_115)] [**`medi.`**]
- Automatic Deformable Diffusion Tensor Registration for Fiber Population Analysis. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_122)] [**`medi.`**]
- Construction of a Statistical Surgical Plan Atlas for Automated 3D Planning of Femoral Component in Total Hip Arthroplasty. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_86)] [**`medi.`**]
- Construction of Hierarchical Multi-Organ Statistical Atlases and Their Application to Multi-Organ Segmentation from CT Images. [[PUB](https://doi.org/10.1007/978-3-540-85988-8_60)] [**`medi.`**]
- Deformable Ultrasound Registration without Reconstruction. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_123)] [**`medi.`**]
- Diffusion Tensor Image Registration Using Tensor Geometry and Orientation Features. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_109)] [**`medi.`**]
- EEG to MRI Registration Based on Global and Local Similarities of MRI Intensity Distributions. [[PUB](https://doi.org/10.1007/978-3-540-85988-8_91)] [**`medi.`**]
- Effective Incorporation of Spatial Information in a Mutual Information Based 3D-2D Registration of a CT Volume to X-Ray Images. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_111)] [**`medi.`**]
- Fast Motion Tracking of Tagged MRI Using Angle-Preserving Meshless Registration. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_38)] [**`medi.`**]
- Fast Musculoskeletal Registration Based on Shape Matching. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_99)] [**`medi.`**]
- Fieldmap-Free Retrospective Registration and Distortion Correction for EPI-Based Functional Imaging. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_33)] [**`medi.`**]
- GPU Accelerated Non-rigid Registration for the Evaluation of Cardiac Function. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_106)] [**`medi.`**]
- Improving Parenchyma Segmentation by Simultaneous Estimation of Tissue Property T1 Map and Group-Wise Registration of Inversion Recovery MR Breast Images. [[PUB](https://doi.org/10.1007/978-3-540-85988-8_41)] [**`medi.`**]
- Influence of Organ Motion and Contrast Enhancement on Image Registration. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_114)] [**`medi.`**]
- Localization of Pelvic Anatomical Coordinate System Using US/Atlas Registration for Total Hip Replacement. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_105)] [**`medi.`**]
- Location Registration and Recognition (LRR) for Longitudinal Evaluation of Corresponding Regions in CT Volumes. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_119)] [**`medi.`**]
- Long Bone X-Ray Image Stitching Using Camera Augmented Mobile C-Arm. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_69)]
- Motion Correction in Respiratory Gated Cardiac PET/CT Using Multi-scale Optical Flow. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_19)]
- Non-rigid Image Registration with SalphaSFilters. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_107)] [**`medi.`**]
- Nonrigid Registration of Dynamic Renal MR Images Using a Saliency Based MRF Model. [[PUB](https://doi.org/10.1007/978-3-540-85988-8_92)] [**`medi.`**]
- Physically-Based Validation of Deformable Medical Image Registration. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_100)] [**`medi.`**]
- Reducing Motion Artifacts in 3-D Breast Ultrasound Using Non-linear Registration. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_120)] [**`medi.`**]
- Registration of 4D Time-Series of Cardiac Images with Multichannel Diffeomorphic Demons. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_117)] [**`medi.`**]
- Robust Brain Registration Using Adaptive Probabilistic Atlas. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_125)] [**`medi.`**]
- Semi-automatic Reference Standard Construction for Quantitative Evaluation of Lung CT Registration. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_121)] [**`medi.`**]
- Spherical Demons: Fast Surface Registration. [[PUB](https://doi.org/10.1007/978-3-540-85988-8_89)]
- Symmetric Log-Domain Diffeomorphic Registration: A Demons-Based Approach. [[PUB](https://doi.org/10.1007/978-3-540-85988-8_90)] [**`medi.`**]
- Symmetric Nonrigid Image Registration: Application to Average Brain Templates Construction. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_108)] [**`medi.`**]
- The Zernike Expansion - An Example of a Merit Function for 2D/3D Registration Based on Orthogonal Functions. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_116)]
- Using Curve-Fitting of Curvilinear Features for Assessing Registration of Clinical Neuropathology with in Vivo MRI. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_126)] [**`medi.`**]
- Volume Reconstruction by Inverse Interpolation: Application to Interleaved MR Motion Correction. [[PUB](https://doi.org/10.1007/978-3-540-85988-8_95)] [**`medi.`**]
- Volumetric Ultrasound Panorama Based on 3D SIFT. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_7)]
- Weight Preserving Image Registration for Monitoring Disease Progression in Lung CT. [[PUB](https://doi.org/10.1007/978-3-540-85990-1_104)] [**`medi.`**]

### MM
- Discovering panoramas in web videos. [[PUB](https://doi.org/10.1145/1459359.1459404)]
- Near-duplicate keyframe retrieval by nonrigid image matching. [[PUB](https://doi.org/10.1145/1459359.1459366)]
- Randomized sub-vectors hashing for high-dimensional image feature matching. [[PUB](https://doi.org/10.1145/1459359.1459465)] [**`oth.`**]

### SIGIR
- AdImage: video advertising by image matching and ad scheduling optimization. [[PUB](https://doi.org/10.1145/1390334.1390494)] [**`oth.`**]

### VLDB
- Interactive source registration in community-oriented information integration. [[PUB](http://www.vldb.org/pvldb/vol1/1453887.pdf)]
- RIDE: a tool for interactive source registration in community-oriented information integration. [[PUB](http://www.vldb.org/pvldb/vol1/1454202.pdf)]

## 2007

### CVPR
- Accurately measuring human movement using articulated ICP with soft-joint constraints and a repository of articulated models. [[PUB](https://doi.org/10.1109/CVPR.2007.383302)]
- Efficient MRF Deformation Model for Non-Rigid Image Matching. [[PUB](https://doi.org/10.1109/CVPR.2007.383205)] [**`oth.`**]
- Fourier Methods for Nonparametric Image Registration. [[PUB](https://doi.org/10.1109/CVPR.2007.383424)] [**`oth.`**]
- Free-Form Nonrigid Image Registration Using Generalized Elastic Nets. [[PUB](https://doi.org/10.1109/CVPR.2007.382988)]
- Gradient Intensity: A New Mutual Information-Based Registration Method. [[PUB](https://doi.org/10.1109/CVPR.2007.383425)]
- Groupwise Shape Registration on Raw Edge Sequence via A Spatio-Temporal Generative Model. [[PUB](https://doi.org/10.1109/CVPR.2007.383023)]
- High Distortion and Non-Structural Image Matching via Feature Co-occurrence. [[PUB](https://doi.org/10.1109/CVPR.2007.383127)]
- Image Matching via Saliency Region Correspondences. [[PUB](https://doi.org/10.1109/CVPR.2007.382973)]
- Improved Video Registration using Non-Distinctive Local Image Features. [[PUB](https://doi.org/10.1109/CVPR.2007.382989)] [**`data.`**]
- Keypoint Descriptors for Matching Across Multiple Image Modalities and Non-linear Intensity Variations. [[PUB](https://doi.org/10.1109/CVPR.2007.383426)]
- Local Shape Registration Using Boundary-Constrained Match of Skeletons. [[PUB](https://doi.org/10.1109/CVPR.2007.383427)]
- Map-Enhanced UAV Image Sequence Registration and Synchronization of Multiple Image Sequences. [[PUB](https://doi.org/10.1109/CVPR.2007.383428)]
- Matching Local Self-Similarities across Images and Videos. [[PUB](https://doi.org/10.1109/CVPR.2007.383198)]
- Metropolis-Hasting techniques for finite-element-based registration. [[PUB](https://doi.org/10.1109/CVPR.2007.383422)]
- Offline Signature Verification Using Online Handwriting Registration. [[PUB](https://doi.org/10.1109/CVPR.2007.383263)] [**`data.`**]
- Optimal Step Nonrigid ICP Algorithms for Surface Registration. [[PUB](https://doi.org/10.1109/CVPR.2007.383165)]
- Precise Registration of 3D Models To Images by Swarming Particles. [[PUB](https://doi.org/10.1109/CVPR.2007.383167)] [**`rs.`**]
- Real-Time Image Matching Based on Multiple View Kernel Projection. [[PUB](https://doi.org/10.1109/CVPR.2007.383430)] [**`oth.`**]
- Recognizing Faces of Moving People by Hierarchical Image-Set Matching. [[PUB](https://doi.org/10.1109/CVPR.2007.383396)]
- Research issues in image registration for remote sensing. [[PUB](https://doi.org/10.1109/CVPR.2007.383423)] [**`rs.`**]
- Seamless Mosaicing of Image-Based Texture Maps. [[PUB](https://doi.org/10.1109/CVPR.2007.383078)] [**`oth.`**]
- Shape Representation and Registration using Vector Distance Functions. [[PUB](https://doi.org/10.1109/CVPR.2007.383189)]
- Topology Preserving Log-Unbiased Nonlinear Image Registration: Theory and Implementation. [[PUB](https://doi.org/10.1109/CVPR.2007.383144)]

### ICCV
- 3-D Metric Reconstruction and Registration of Images of Near-planar Surfaces. [[PUB](https://doi.org/10.1109/ICCV.2007.4409081)]
- 3D object recognition from range images using pyramid matching. [[PUB](https://doi.org/10.1109/ICCV.2007.4408829)]
- A Database and Evaluation Methodology for Optical Flow. [[PUB](https://doi.org/10.1109/ICCV.2007.4408903)] [**`oth.`**]
- A Robust Algorithm for Fiber-Bundle Atlas Construction. [[PUB](https://doi.org/10.1109/ICCV.2007.4409143)]
- A Robust Graph-Based Method for The General Correspondence Problem Demonstrated on Image Stitching. [[PUB](https://doi.org/10.1109/ICCV.2007.4408884)] [**`oth.`**]
- A Statistical Approach to Determine Symmetrical Solutions for the Registration of 3D Knee Implant Models to Sagittal Fluoroscopy Images. [[PUB](https://doi.org/10.1109/ICCV.2007.4409158)] [**`pc.`**]
- A systematic approach for 2D-image to 3D-range registration in urban environments. [[PUB](https://doi.org/10.1109/ICCV.2007.4409215)] [**`nat.`**]
- A Unified and Efficient Approach for Free-form Deformable Registration. [[PUB](https://doi.org/10.1109/ICCV.2007.4409160)] [**`medi.`**]
- Correspondence Transfer for the Registration of Multimodal Images. [[PUB](https://doi.org/10.1109/ICCV.2007.4409074)] [**`medi.`**]
- Deformable Image Mosaicing for Optical Biopsy. [[PUB](https://doi.org/10.1109/ICCV.2007.4409111)] [**`medi.`**]
- Direct Estimation of Non-Rigid Registrations with Image-Based Self-Occlusion Reasoning. [[PUB](https://doi.org/10.1109/ICCV.2007.4408989)]
- Dynamically consistent optical flow estimation. [[PUB](https://doi.org/10.1109/ICCV.2007.4408889)] [**`oth.`**]
- Estimation of the Epipole using Optical Flow at Antipodal Points. [[PUB](https://doi.org/10.1109/ICCV.2007.4409191)] [**`oth.`**]
- Gradient Intensity-Based Registration of Multi-Modal Images of the Brain. [[PUB](https://doi.org/10.1109/ICCV.2007.4409080)]
- Improved FFD B-Spline Image Registration. [[PUB](https://doi.org/10.1109/ICCV.2007.4409161)] [**`medi.`**]
- Interactive Search for Image Categories by Mental Matching. [[PUB](https://doi.org/10.1109/ICCV.2007.4409072)]
- Lung Nodule Growth Analysis from 3D CT Data with a Coupled Segmentation and Registration Framework. [[PUB](https://doi.org/10.1109/ICCV.2007.4409150)] [**`medi.`**]
- Motion Analysis of Endovascular Stent-Grafts by MDL Based Registration. [[PUB](https://doi.org/10.1109/ICCV.2007.4409149)] [**`medi.`**]
- Multi-start Method with Prior Learning for Image Registration. [[PUB](https://doi.org/10.1109/ICCV.2007.4409159)]
- Non-Rigid Image Registration using a Hierarchical Partition of Unity Finite Element Method. [[PUB](https://doi.org/10.1109/ICCV.2007.4409078)] [**`oth.`**]
- Optimization and Learning for Registration of Moving Dynamic Textures. [[PUB](https://doi.org/10.1109/ICCV.2007.4409036)] [**`dep.`**]
- Optimizing Image Registration by Mutually Exclusive Scale Components. [[PUB](https://doi.org/10.1109/ICCV.2007.4409079)] [**`rs.`**]
- Pairwise Similarities across Images for Multiple View Rigid/Non-Rigid Segmentation and Registration. [[PUB](https://doi.org/10.1109/ICCV.2007.4408967)]
- Registration of anatomical images using geodesic paths of diffeomorphisms parameterized with stationary vector fields. [[PUB](https://doi.org/10.1109/ICCV.2007.4409126)]
- Robust Image Registration using Mixtures of t-distributions. [[PUB](https://doi.org/10.1109/ICCV.2007.4409127)]
- Semiautomatic registration between ground-level panoramas and an orthorectified aerial image for building modeling. [[PUB](https://doi.org/10.1109/ICCV.2007.4409213)] [**`rs.`**]
- The 3D-3D Registration Problem Revisited. [[PUB](https://doi.org/10.1109/ICCV.2007.4409077)] [**`pc.`**]
- USSR: A Unified Framework for Simultaneous Smoothing, Segmentation, and Registration of Multiple Images. [[PUB](https://doi.org/10.1109/ICCV.2007.4408969)]

### IJCAI
- Feature Mining and Neuro-Fuzzy Inference System for Steganalysis of LSB Matching Stegangoraphy in Grayscale Images. [[PUB](http://ijcai.org/Proceedings/07/Papers/451.pdf)]

### TPAMI
- A Bayesian Approach to Deformed Pattern Matching of Iris Images. [[PUB](https://doi.org/10.1109/TPAMI.2007.1006)]
- A Statistics-Based Approach to Binary Image Registration with Uncertainty Analysis. [[PUB](https://doi.org/10.1109/TPAMI.2007.250603)] [**`rs.`**]
- Conformal Geometry and Its Applications on 3D Shape Matching, Recognition, and Stitching. [[PUB](https://doi.org/10.1109/TPAMI.2007.1050)] [**`oth.`**]
- Methods for Fine Registration of Cadastre Graphs to Images. [[PUB](https://doi.org/10.1109/TPAMI.2007.1108)] [**`rs.`**]
- Multiscale Joint Segmentation and Registration of Image Morphology. [[PUB](https://doi.org/10.1109/TPAMI.2007.1120)] [**`medi.`**]
- Registration of Challenging Image Pairs: Initialization, Estimation, and Decision. [[PUB](https://doi.org/10.1109/TPAMI.2007.1116)]
- The Asymmetry of Image Registration and Its Application to Face Tracking. [[PUB](https://doi.org/10.1109/TPAMI.2007.1054)]

### IJCV
- Automatic Panoramic Image Stitching using Invariant Features. [[PUB](https://doi.org/10.1007/s11263-006-0002-3)] [**`oth.`**]
- Image Registration of Sectioned Brains. [[PUB](https://doi.org/10.1007/s11263-006-9780-x)]
- Image Registration with Guaranteed Displacement Regularity. [[PUB](https://doi.org/10.1007/s11263-006-8984-4)]
- Information Theoretic Deformable Registration Using Local Image Information. [[PUB](https://doi.org/10.1007/s11263-006-8704-0)] [**`medi.`**]
- Kernel Spectral Matched Filter for Hyperspectral Imagery. [[PUB](https://doi.org/10.1007/s11263-006-6689-3)] [**`rs.`**]
- Multi-View Stereo Reconstruction and Scene Flow Estimation with a Global Image-Based Matching Score. [[PUB](https://doi.org/10.1007/s11263-006-8671-5)] [**`oth.`**]
- Non-Rigid Multi-Modal Image Registration Using Cross-Cumulative Residual Entropy. [[PUB](https://doi.org/10.1007/s11263-006-0011-2)]
- Prior-based Segmentation and Shape Registration in the Presence of Perspective Distortion. [[PUB](https://doi.org/10.1007/s11263-006-9042-y)]
- Registration of 3D Points Using Geometric Algebra and Tensor Voting. [[PUB](https://doi.org/10.1007/s11263-007-0038-z)]
- Reverse Optical Flow for Self-Supervised Adaptive Autonomous Robot Navigation. [[PUB](https://doi.org/10.1007/s11263-006-0024-x)]

### TMI
- A Deformable Registration Method for Automated Morphometry of MRI Brain Images in Neuropsychiatric Research. [[PUB](https://doi.org/10.1109/TMI.2007.892512)]
- A New Validation Method for X-ray Mammogram Registration Algorithms Using a Projection Model of Breast X-ray Compression. [[PUB](https://doi.org/10.1109/TMI.2007.903569)] [**`medi.`**]
- Accounting for Signal Loss Due to Dephasing in the Correction of Distortions in Gradient-Echo EPI Via Nonrigid Registration. [[PUB](https://doi.org/10.1109/TMI.2007.901987)]
- Automated Finite-Element Analysis for Deformable Registration of Prostate Images. [[PUB](https://doi.org/10.1109/TMI.2007.898810)] [**`medi.`**]
- Brain Functional Localization: A Survey of Image Registration Techniques. [[PUB](https://doi.org/10.1109/TMI.2007.892508)]
- Estimating 3-D Respiratory Motion From Orbiting Views by Tomographic Image Registration. [[PUB](https://doi.org/10.1109/TMI.2006.889719)] [**`medi.`**]
- Explicit Incorporation of Prior Anatomical Information Into a Nonrigid Registration of Thoracic and Abdominal CT and 18-FDG Whole-Body Emission PET Images. [[PUB](https://doi.org/10.1109/TMI.2006.889712)] [**`medi.`**]
- Fast and Accurate Automatic Registration for MR-Guided Procedures Using Active Microcoils. [[PUB](https://doi.org/10.1109/TMI.2006.889748)] [**`medi.`**]
- Motion Correction for Coronary Stent Reconstruction From Rotational X-ray Projection Sequences. [[PUB](https://doi.org/10.1109/TMI.2007.901005)] [**`medi.`**]
- Point-Based Rigid-Body Registration Using an Unscented Kalman Filter. [[PUB](https://doi.org/10.1109/TMI.2007.901984)]
- Registration of Multiview Real-Time 3-D Echocardiographic Sequences. [[PUB](https://doi.org/10.1109/TMI.2007.903568)] [**`medi.`**]
- Simultaneous Registration and Parcellation of Bilateral Hippocampal Surface Pairs for Local Asymmetry Quantification. [[PUB](https://doi.org/10.1109/TMI.2007.892502)] [**`medi.`**]
- Statistical Properties of Jacobian Maps and the Realization of Unbiased Large-Deformation Nonlinear Image Registration. [[PUB](https://doi.org/10.1109/TMI.2007.892646)]
- Surface-Constrained Volumetric Brain Registration Using Harmonic Mappings. [[PUB](https://doi.org/10.1109/TMI.2007.901432)] [**`medi.`**]
- Symmetric Data Attachment Terms for Large Deformation Image Registration. [[PUB](https://doi.org/10.1109/TMI.2007.898813)] [**`medi.`**]

### MIA
- Clinical validation of vessel-based registration for correction of brain-shift. [[PUB](https://doi.org/10.1016/j.media.2007.06.008)] [**`medi.`**]
- Correction of susceptibility artifacts in diffusion tensor data using non-linear registration. [[PUB](https://doi.org/10.1016/j.media.2007.05.004)]
- Efficient computational fluid dynamics mesh generation by image registration. [[PUB](https://doi.org/10.1016/j.media.2007.06.011)]
- Gray-scale and geometric registration of full-field digital and film-screen mammograms. [[PUB](https://doi.org/10.1016/j.media.2006.11.003)]
- Removal of local and biased global maxima in intensity-based registration. [[PUB](https://doi.org/10.1016/j.media.2006.12.001)]
- Robust registration procedures for endoscopic imaging. [[PUB](https://doi.org/10.1016/j.media.2007.04.006)]
- Validation of vessel-based registration for correction of brain shift. [[PUB](https://doi.org/10.1016/j.media.2007.04.002)] [**`medi.`**]

### MICCAI
- 3D/2D Image Registration: The Impact of X-Ray Views and Their Number. [[PUB](https://doi.org/10.1007/978-3-540-75757-3_55)] [**`medi.`**]
- A Duality Based Algorithm for TV- L 1-Optical-Flow Image Registration. [[PUB](https://doi.org/10.1007/978-3-540-75759-7_62)]
- A Point-Wise Quantification of Asymmetry Using Deformation Fields: Application to the Study of the Crouzon Mouse Model. [[PUB](https://doi.org/10.1007/978-3-540-75759-7_55)]
- Cortical Hemisphere Registration Via Large Deformation Diffeomorphic Metric Curve Mapping. [[PUB](https://doi.org/10.1007/978-3-540-75757-3_23)] [**`medi.`**]
- Customised Cytoarchitectonic Probability Maps Using Deformable Registration: Primary Auditory Cortex. [[PUB](https://doi.org/10.1007/978-3-540-75759-7_92)] [**`medi.`**]
- De-enhancing the Dynamic Contrast-Enhanced Breast MRI for Robust Registration. [[PUB](https://doi.org/10.1007/978-3-540-75757-3_113)] [**`medi.`**]
- Deformable 2D-3D Registration of the Pelvis with a Limited Field of View, Using Shape Statistics. [[PUB](https://doi.org/10.1007/978-3-540-75759-7_63)]
- Deformable Density Matching for 3D Non-rigid Registration of Shapes. [[PUB](https://doi.org/10.1007/978-3-540-75757-3_114)] [**`medi.`**]
- Detecting Mechanical Abnormalities in Prostate Tissue Using FE-Based Image Registration. [[PUB](https://doi.org/10.1007/978-3-540-75759-7_30)] [**`medi.`**]
- Fiducial-Free Registration Procedure for Navigated Bronchoscopy. [[PUB](https://doi.org/10.1007/978-3-540-75757-3_58)] [**`medi.`**]
- Generalized Surface Flows for Deformable Registration and Cortical Matching. [[PUB](https://doi.org/10.1007/978-3-540-75757-3_84)] [**`medi.`**]
- Global Registration of Multiple Point Sets: Feasibility and Applications in Multi-fragment Fracture Fixation. [[PUB](https://doi.org/10.1007/978-3-540-75759-7_114)]
- Groupwise Combined Segmentation and Registration for Atlas Construction. [[PUB](https://doi.org/10.1007/978-3-540-75757-3_65)] [**`medi.`**]
- How Do Registration Parameters Affect Quantitation of Lung Kinematics?. [[PUB](https://doi.org/10.1007/978-3-540-75757-3_99)] [**`medi.`**]
- Longitudinal Cortical Registration for Developing Neonates. [[PUB](https://doi.org/10.1007/978-3-540-75759-7_16)] [**`medi.`**]
- Measuring Brain Variability Via Sulcal Lines Registration: A Diffeomorphic Approach. [[PUB](https://doi.org/10.1007/978-3-540-75757-3_82)] [**`medi.`**]
- Methods for Inverting Dense Displacement Fields: Evaluation in Brain Image Registration. [[PUB](https://doi.org/10.1007/978-3-540-75757-3_109)]
- Motion and Positional Error Correction for Cone Beam 3D-Reconstruction with Mobile C-Arms. [[PUB](https://doi.org/10.1007/978-3-540-75757-3_22)] [**`medi.`**]
- New Motion Correction Models for Automatic Identification of Renal Transplant Rejection. [[PUB](https://doi.org/10.1007/978-3-540-75759-7_29)] [**`medi.`**]
- Non-parametric Diffeomorphic Image Registration with the Demons Algorithm. [[PUB](https://doi.org/10.1007/978-3-540-75759-7_39)] [**`medi.`**]
- Non-rigid Image Registration Using Graph-cuts. [[PUB](https://doi.org/10.1007/978-3-540-75757-3_111)] [**`medi.`**]
- Non-rigid Registration of Pre-procedural MR Images with Intra-procedural Unenhanced CT Images for Improved Targeting of Tumors During Liver Radiofrequency Ablations. [[PUB](https://doi.org/10.1007/978-3-540-75759-7_117)] [**`medi.`**]
- Non-rigid Surface Registration Using Spherical Thin-Plate Splines. [[PUB](https://doi.org/10.1007/978-3-540-75757-3_45)]
- Nonlinear Registration of Diffusion MR Images Based on Fiber Bundles. [[PUB](https://doi.org/10.1007/978-3-540-75757-3_43)] [**`medi.`**]
- Nonrigid Image Registration with Subdivision Lattices: Application to Cardiac MR Image Analysis. [[PUB](https://doi.org/10.1007/978-3-540-75757-3_41)] [**`medi.`**]
- On Fiducial Target Registration Error in the Presence of Anisotropic Noise. [[PUB](https://doi.org/10.1007/978-3-540-75759-7_76)] [**`medi.`**]
- Online Estimation of the Target Registration Error for n -Ocular Optical Tracking Systems. [[PUB](https://doi.org/10.1007/978-3-540-75759-7_79)] [**`medi.`**]
- Quality-Based Registration and Reconstruction of Optical Tomography Volumes. [[PUB](https://doi.org/10.1007/978-3-540-75759-7_87)] [**`medi.`**]
- Real-Time SPECT and 2D Ultrasound Image Registration. [[PUB](https://doi.org/10.1007/978-3-540-75759-7_27)] [**`medi.`**]
- Registration of Cardiac SPECT/CT Data Through Weighted Intensity Co-occurrence Priors. [[PUB](https://doi.org/10.1007/978-3-540-75757-3_88)] [**`medi.`**]
- Registration of High Angular Resolution Diffusion MRI Images Using 4 th  Order Tensors. [[PUB](https://doi.org/10.1007/978-3-540-75757-3_110)] [**`medi.`**]
- Registration of Lung Tissue Between Fluoroscope and CT Images: Determination of Beam Gating Parameters in Radiotherapy. [[PUB](https://doi.org/10.1007/978-3-540-75757-3_91)] [**`medi.`**]
- Segmentation-Driven 2D-3D Registration for Abdominal Catheter Interventions. [[PUB](https://doi.org/10.1007/978-3-540-75759-7_64)]
- Shape Registration by Simultaneously Optimizing Representation and Transformation. [[PUB](https://doi.org/10.1007/978-3-540-75759-7_98)] [**`medi.`**]
- Similarity Metrics for Groupwise Non-rigid Registration. [[PUB](https://doi.org/10.1007/978-3-540-75759-7_66)] [**`medi.`**]
- Simulation and Fully Automatic Multimodal Registration of Medical Ultrasound. [[PUB](https://doi.org/10.1007/978-3-540-75757-3_17)] [**`medi.`**]
- Spatio-temporal Registration of Real Time 3D Ultrasound to Cardiovascular MR Sequences. [[PUB](https://doi.org/10.1007/978-3-540-75757-3_42)] [**`medi.`**]
- Statistical Atlases of Bone Anatomy: Construction, Iterative Improvement and Validation. [[PUB](https://doi.org/10.1007/978-3-540-75757-3_61)] [**`medi.`**]
- Thoracic CT-PET Registration Using a 3D Breathing Model. [[PUB](https://doi.org/10.1007/978-3-540-75757-3_76)] [**`medi.`**]
- Unbiased White Matter Atlas Construction Using Diffusion Tensor Images. [[PUB](https://doi.org/10.1007/978-3-540-75759-7_26)] [**`medi.`**]

### IPMI
- A Hamiltonian Particle Method for Diffeomorphic Image Registration. [[PUB](https://doi.org/10.1007/978-3-540-73273-0_33)] [**`medi.`**]
- A Marginalized MAP Approach and EM Optimization for Pair-Wise Registration. [[PUB](https://doi.org/10.1007/978-3-540-73273-0_55)] [**`medi.`**]
- Adaptive Non-rigid Registration of Real Time 3D Ultrasound to Cardiovascular MR Images. [[PUB](https://doi.org/10.1007/978-3-540-73273-0_5)] [**`medi.`**]
- Atlas-to-Image Non-rigid Registration by Minimization of Conditional Local Entropy. [[PUB](https://doi.org/10.1007/978-3-540-73273-0_27)] [**`medi.`**]
- Brain Image Registration Using Cortically Constrained Harmonic Mappings. [[PUB](https://doi.org/10.1007/978-3-540-73273-0_30)] [**`medi.`**]
- Comparing Pairwise and Simultaneous Joint Registrations of Decorrelating Interval Exams Using Entropic Graphs. [[PUB](https://doi.org/10.1007/978-3-540-73273-0_23)] [**`medi.`**]
- Digital Homeomorphisms in Deformable Registration. [[PUB](https://doi.org/10.1007/978-3-540-73273-0_18)] [**`medi.`**]
- Fully Automated Registration of First-Pass Myocardial Perfusion MRI Using Independent Component Analysis. [[PUB](https://doi.org/10.1007/978-3-540-73273-0_45)] [**`medi.`**]
- Geometry Driven Volumetric Registration. [[PUB](https://doi.org/10.1007/978-3-540-73273-0_56)] [**`medi.`**]
- Imaging Brain Activation Streams from Optical Flow Computation on 2-Riemannian Manifolds. [[PUB](https://doi.org/10.1007/978-3-540-73273-0_39)]
- Insight into Efficient Image Registration Techniques and the Demons Algorithm. [[PUB](https://doi.org/10.1007/978-3-540-73273-0_41)] [**`medi.`**]
- Inter and Intra-modal Deformable Registration: Continuous Deformations Meet Efficient Optimal Linear Programming. [[PUB](https://doi.org/10.1007/978-3-540-73273-0_34)] [**`medi.`**]
- Learning Best Features and Deformation Statistics for Hierarchical Registration of MR Brain Images. [[PUB](https://doi.org/10.1007/978-3-540-73273-0_14)] [**`medi.`**]
- Registration-Derived Estimates of Local Lung Expansion as Surrogates for Regional Ventilation. [[PUB](https://doi.org/10.1007/978-3-540-73273-0_63)] [**`medi.`**]

### MM
- Adjusting route panoramas with condensed image slices. [[PUB](https://doi.org/10.1145/1291233.1291418)] [**`oth.`**]
- Large head movement tracking using sift-based registration. [[PUB](https://doi.org/10.1145/1291233.1291416)] [**`pc.`**]
- LogoSeeker: a system for detecting and matching logos in natural images. [[PUB](https://doi.org/10.1145/1291233.1291272)]

## 2006

### CVPR
- A General Framework and New Alignment Criterion for Dense Optical Flow. [[PUB](https://doi.org/10.1109/CVPR.2006.25)] [**`oth.`**]
- Cosegmentation of Image Pairs by Histogram Matching - Incorporating a Global Constraint into MRFs. [[PUB](https://doi.org/10.1109/CVPR.2006.91)]
- Coupled Bayesian Framework for Dual Energy Image Registration. [[PUB](https://doi.org/10.1109/CVPR.2006.93)]
- Fully Automatic Registration of 3D Point Clouds. [[PUB](https://doi.org/10.1109/CVPR.2006.122)] [**`pc.`**]
- Groupwise point pattern registration using a novel CDF-based Jensen-Shannon Divergence. [[PUB](https://doi.org/10.1109/CVPR.2006.131)] [**`pc.`**]
- Image Matching Using Photometric Information. [[PUB](https://doi.org/10.1109/CVPR.2006.144)]
- Learning a manifold-constrained map between image sets: applications to matching and pose estimation. [[PUB](https://doi.org/10.1109/CVPR.2006.165)]
- New Method of Probability Density Estimation with Application to Mutual Information Based Image Registration. [[PUB](https://doi.org/10.1109/CVPR.2006.206)]
- Non-rigid Image Registration Using Geometric Features and Local Salient Region Features. [[PUB](https://doi.org/10.1109/CVPR.2006.208)]
- Nonparametric Priors on the Space of Joint Intensity Distributions for Non-Rigid Multi-Modal Image Registration. [[PUB](https://doi.org/10.1109/CVPR.2006.211)] [**`dep.`**]
- Piecewise Image Registration in the Presence of Multiple Large Motions. [[PUB](https://doi.org/10.1109/CVPR.2006.225)] [**`oth.`**]
- Scale-Driven Iterative Optimization for Brain Extraction and Registration. [[PUB](https://doi.org/10.1109/CVPR.2006.266)] [**`medi.`**]
- Seamless Image Stitching of Scenes with Large Motions and Exposure Differences. [[PUB](https://doi.org/10.1109/CVPR.2006.268)] [**`oth.`**]
- Shape Representation based on Integral Kernels: Application to Image Matching and Segmentation. [[PUB](https://doi.org/10.1109/CVPR.2006.277)] [**`oth.`**]
- Simultaneous Registration and Modeling of Deformable Shapes. [[PUB](https://doi.org/10.1109/CVPR.2006.280)] [**`oth.`**]
- The Registration Problem Revisited: Optimal Solutions From Points, Lines and Planes. [[PUB](https://doi.org/10.1109/CVPR.2006.307)] [**`pc.`**]
- Unsupervised Learning of Categories from Sets of Partially Matching Image Features. [[PUB](https://doi.org/10.1109/CVPR.2006.322)] [**`dep.`**]

### ECCV
- Algebraic Methods for Direct and Feature Based Registration of Diffusion Tensor Images. [[PUB](https://doi.org/10.1007/11744078_40)]
- Bilateral Filtering-Based Optical Flow Estimation with Occlusion Detection. [[PUB](https://doi.org/10.1007/11744023_17)] [**`oth.`**]
- High Accuracy Optical Flow Serves 3-D Pose Tracking: Exploiting Contour and Flow Based Constraints. [[PUB](https://doi.org/10.1007/11744047_8)] [**`oth.`**]
- Kernel-Predictability: A New Information Measure and Its Application to Image Registration. [[PUB](https://doi.org/10.1007/11744078_39)]
- Space-Time-Scale Registration of Dynamic Scene Reconstructions. [[PUB](https://doi.org/10.1007/11744085_14)]
- Top-Points as Interest Points for Image Matching. [[PUB](https://doi.org/10.1007/11744023_33)] [**`oth.`**]

### TPAMI
- Error Analysis of Robust Optical Flow Estimation by Least Median of Squares Methods for the Varying Illumination Model. [[PUB](https://doi.org/10.1109/TPAMI.2006.185)] [**`oth.`**]
- Multisensor Image Registration via Implicit Similarity. [[PUB](https://doi.org/10.1109/TPAMI.2006.100)]
- Optical Flow 3D Segmentation and Interpretation: A Variational Method with Active Curve Evolution and Level Sets. [[PUB](https://doi.org/10.1109/TPAMI.2006.232)] [**`oth.`**]
- Shape Registration in Implicit Spaces Using Information Theory and Free Form Deformations. [[PUB](https://doi.org/10.1109/TPAMI.2006.171)] [**`medi.`**]

### IJCV
- A Novel Representation and Feature Matching Algorithm for Automatic Pairwise Registration of Range Images. [[PUB](https://doi.org/10.1007/s11263-005-3221-0)] [**`pc.`**]
- Geometry and Convergence Analysis of Algorithms for Registration of 3D Shapes. [[PUB](https://doi.org/10.1007/s11263-006-5167-2)]
- Piecewise-Smooth Dense Optical Flow via Level Sets. [[PUB](https://doi.org/10.1007/s11263-005-6206-0)] [**`oth.`**]

### TMI
- 3-D/2-D registration by integrating 2-D information in 3-D. [[PUB](https://doi.org/10.1109/TMI.2005.859715)] [**`medi.`**]
- A Cross Validation Study of Deep Brain Stimulation Targeting: From Experts to Atlas-Based, Segmentation-Based and Automatic Registration Algorithms. [[PUB](https://doi.org/10.1109/TMI.2006.882129)] [**`medi.`**]
- A protocol for evaluation of similarity measures for rigid registration. [[PUB](https://doi.org/10.1109/TMI.2006.874963)]
- Biventricular myocardial strains via nonrigid registration of AnFigatomical NURBS models. [[PUB](https://doi.org/10.1109/TMI.2005.861015)]
- Deformable segmentation of 3-D ultrasound prostate images using statistical texture matching method. [[PUB](https://doi.org/10.1109/TMI.2005.862744)]
- Learning-based deformable registration of MR brain images. [[PUB](https://doi.org/10.1109/TMI.2006.879320)]
- Lung motion correction on respiratory gated 3-D PET/CT images. [[PUB](https://doi.org/10.1109/TMI.2006.870892)]
- Mammogram registration: a phantom-based evaluation of compressed Breast Thickness variation effects. [[PUB](https://doi.org/10.1109/TMI.2005.862204)] [**`medi.`**]
- Nonlinear motion correction of respiratory-gated lung SPECT images. [[PUB](https://doi.org/10.1109/TMI.2006.871546)] [**`medi.`**]
- Nonrigid 2-D/3-D Registration for Patient Specific Bronchoscopy Simulation With Statistical Shape Modeling: Phantom Validation. [[PUB](https://doi.org/10.1109/TMI.2006.883452)] [**`medi.`**]
- Self-calibrating 3D-ultrasound-based bone registration for minimally invasive orthopedic surgery. [[PUB](https://doi.org/10.1109/TMI.2005.862736)] [**`medi.`**]
- Super-resolution registration using tissue-classified distance fields. [[PUB](https://doi.org/10.1109/TMI.2005.862151)]
- Validation of bone segmentation and improved 3-D registration using contour coherency in CT data. [[PUB](https://doi.org/10.1109/TMI.2005.863834)] [**`medi.`**]

### MIA
- An information theoretic approach for non-rigid image registration using voxel class probabilities. [[PUB](https://doi.org/10.1016/j.media.2005.03.004)] [**`pc.`**]
- Automatic elastic image registration by interpolation of 3D rotations and translations from discrete rigid-body transformations. [[PUB](https://doi.org/10.1016/j.media.2006.09.002)]
- Automatic registration of portal images and volumetric CT for patient positioning in radiation therapy. [[PUB](https://doi.org/10.1016/j.media.2005.06.002)] [**`medi.`**]
- Cadaver validation of intensity-based ultrasound to CT registration. [[PUB](https://doi.org/10.1016/j.media.2006.01.003)] [**`medi.`**]
- Deformable registration of brain tumor images via a statistical model of tumor-induced deformation. [[PUB](https://doi.org/10.1016/j.media.2006.06.005)] [**`medi.`**]
- Deformable registration of diffusion tensor MR images with explicit orientation optimization. [[PUB](https://doi.org/10.1016/j.media.2006.06.004)] [**`medi.`**]
- Intra-subject elastic registration of 3D ultrasound images. [[PUB](https://doi.org/10.1016/j.media.2006.06.008)] [**`medi.`**]
- Lagrangian frame diffeomorphic image registration: Morphometric comparison of human and chimpanzee cortex. [[PUB](https://doi.org/10.1016/j.media.2005.03.005)]
- Medical image registration with partial data. [[PUB](https://doi.org/10.1016/j.media.2005.03.006)] [**`medi.`**]
- Multi-modal image set registration and atlas formation. [[PUB](https://doi.org/10.1016/j.media.2005.03.002)]
- Normalized mutual information based registration using k-means clustering and shading correction. [[PUB](https://doi.org/10.1016/j.media.2005.03.009)]
- Piecewise affine registration of biological images for volume reconstruction. [[PUB](https://doi.org/10.1016/j.media.2005.03.008)]
- Retrospective evaluation of a topology preserving non-rigid registration method. [[PUB](https://doi.org/10.1016/j.media.2006.01.001)]
- Robust mosaicing with correction of motion distortions and tissue deformations for in vivo fibered microscopy. [[PUB](https://doi.org/10.1016/j.media.2006.06.006)] [**`medi.`**]
- Statistical representation of high-dimensional deformation fields with application to statistically constrained 3D warping. [[PUB](https://doi.org/10.1016/j.media.2006.06.007)] [**`oth.`**]
- Symmetric image registration. [[PUB](https://doi.org/10.1016/j.media.2005.03.003)]

### MICCAI
- &quot;Virtual Touch&quot;: An Efficient Registration Method for Catheter Navigation in Left Atrium. [[PUB](https://doi.org/10.1007/11866565_54)] [**`medi.`**]
- 2D/3D Registration for Measurement of Implant Alignment After Total Hip Replacement. [[PUB](https://doi.org/10.1007/11866763_80)]
- 3D/2D Model-to-Image Registration Applied to TIPS Surgery. [[PUB](https://doi.org/10.1007/11866763_81)] [**`medi.`**]
- 4D Shape Registration for Dynamic Electrophysiological Cardiac Mapping. [[PUB](https://doi.org/10.1007/11866763_64)] [**`medi.`**]
- A High-Order Solution for the Distribution of Target Registration Error in Rigid-Body Point-Based Registration. [[PUB](https://doi.org/10.1007/11866763_74)]
- A New Method for CT to Fluoroscope Registration Based on Unscented Kalman Filter. [[PUB](https://doi.org/10.1007/11866565_109)] [**`medi.`**]
- A New Registration/Visualization Paradigm for CT-Fluoroscopy Guided RF Liver Ablation. [[PUB](https://doi.org/10.1007/11866565_108)] [**`medi.`**]
- Affine and Deformable Registration Based on Polynomial Expansion. [[PUB](https://doi.org/10.1007/11866565_105)] [**`medi.`**]
- Affine Registration of Diffusion Tensor MR Images. [[PUB](https://doi.org/10.1007/11866763_77)] [**`medi.`**]
- Analytic Expressions for Fiducial and Surface Target Registration Error. [[PUB](https://doi.org/10.1007/11866763_78)] [**`medi.`**]
- Automatic Point Landmark Matching for Regularizing Nonlinear Intensity Registration: Application to Thoracic CT Images. [[PUB](https://doi.org/10.1007/11866763_87)] [**`medi.`**]
- Backward-Warping Ultrasound Reconstruction for Improving Diagnostic Value and Registration. [[PUB](https://doi.org/10.1007/11866763_92)] [**`medi.`**]
- Biomechanically Based Elastic Breast Registration Using Mass Tensor Simulation. [[PUB](https://doi.org/10.1007/11866763_88)] [**`medi.`**]
- Bronchoscope Tracking Based on Image Registration Using Multiple Initial Starting Points Estimated by Motion Prediction. [[PUB](https://doi.org/10.1007/11866763_79)] [**`medi.`**]
- Diffeomorphic Registration Using B-Splines. [[PUB](https://doi.org/10.1007/11866763_86)] [**`medi.`**]
- Evaluation on Similarity Measures of a Surface-to-Image Registration Technique for Ultrasound Images. [[PUB](https://doi.org/10.1007/11866763_91)] [**`medi.`**]
- Fast Deformable Registration of 3D-Ultrasound Data Using a Variational Approach. [[PUB](https://doi.org/10.1007/11866565_112)] [**`medi.`**]
- Fast Elastic Registration for Adaptive Radiotherapy. [[PUB](https://doi.org/10.1007/11866763_75)] [**`medi.`**]
- Iconic Feature Registration with Sparse Wavelet Coefficients. [[PUB](https://doi.org/10.1007/11866763_85)] [**`medi.`**]
- Improved Map-Slice-to-Volume Motion Correction with B0 Inhomogeneity Correction: Validation of Activation Detection Algorithms Using ROC Curve Analyses. [[PUB](https://doi.org/10.1007/11866763_34)] [**`medi.`**]
- Integrated Four Dimensional Registration and Segmentation of Dynamic Renal MR Images. [[PUB](https://doi.org/10.1007/11866763_93)] [**`medi.`**]
- Intensity Gradient Based Registration and Fusion of Multi-modal Images. [[PUB](https://doi.org/10.1007/11866763_89)] [**`medi.`**]
- Intensity-Based Volumetric Registration of Contrast-Enhanced MR Breast Images. [[PUB](https://doi.org/10.1007/11866565_82)] [**`medi.`**]
- Markerless Endoscopic Registration and Referencing. [[PUB](https://doi.org/10.1007/11866565_100)] [**`medi.`**]
- Multi-modal Image Registration Using the Generalized Survival Exponential Entropy. [[PUB](https://doi.org/10.1007/11866763_118)] [**`medi.`**]
- New CTA Protocol and 2D-3D Registration Method for Liver Catheterization. [[PUB](https://doi.org/10.1007/11866565_107)]
- Non-rigid 2D-3D Registration with Catheter Tip EM Tracking for Patient Specific Bronchoscope Simulation. [[PUB](https://doi.org/10.1007/11866565_35)]
- Non-rigid Registration of 3D Multi-channel Microscopy Images of Cell Nuclei. [[PUB](https://doi.org/10.1007/11866565_111)] [**`medi.`**]
- Nonrigid 3D Brain Registration Using Intensity/Feature Information. [[PUB](https://doi.org/10.1007/11866565_114)] [**`medi.`**]
- Performance Evaluation of Grid-Enabled Registration Algorithms Using Bronze-Standards. [[PUB](https://doi.org/10.1007/11866763_19)] [**`medi.`**]
- Phase-Based Registration of Multi-view Real-Time Three-Dimensional Echocardiographic Sequences. [[PUB](https://doi.org/10.1007/11866565_75)] [**`medi.`**]
- Physics-Based Elastic Image Registration Using Splines and Including Landmark Localization Uncertainties. [[PUB](https://doi.org/10.1007/11866763_83)] [**`medi.`**]
- Piecewise-Quadrilateral Registration by Optical Flow - Applications in Contrast-Enhanced MR Imaging of the Breast. [[PUB](https://doi.org/10.1007/11866763_84)]
- Preventing Signal Degradation During Elastic Matching of Noisy DCE-MR Eye Images. [[PUB](https://doi.org/10.1007/11866565_102)] [**`medi.`**]
- Ray-Tracing Based Registration for HRCT Images of the Lungs. [[PUB](https://doi.org/10.1007/11866763_82)] [**`medi.`**]
- Registration of Microscopic Iris Image Sequences Using Probabilistic Mesh. [[PUB](https://doi.org/10.1007/11866763_68)] [**`medi.`**]
- Simultaneous Multiple Image Registration Method for T1 Estimation in Breast MRI Images. [[PUB](https://doi.org/10.1007/11866565_106)] [**`medi.`**]
- Transformation Model and Constraints Cause Bias in Statistics on Deformation Fields. [[PUB](https://doi.org/10.1007/11866565_26)]
- Using Registration Uncertainty Visualization in a User Study of a Simple Surgical Task. [[PUB](https://doi.org/10.1007/11866763_49)] [**`medi.`**]

### MM
- Interactive mosaic generation for video navigation. [[PUB](https://doi.org/10.1145/1180639.1180776)]

## 2005

### CVPR
- A Flow-Based Approach to Vehicle Detection and Background Mosaicking in Airborne Video. [[PUB](https://doi.org/10.1109/CVPR.2005.29)] [**`oth.`**]
- Algebraically Accurate Volume Registration Using Euler&apos;s Theorem and the 3-D Pseudo-Polar FFT. [[PUB](https://doi.org/10.1109/CVPR.2005.66)]
- Automatic 3D to 2D Registration for the Photorealistic Rendering of Urban Scenes. [[PUB](https://doi.org/10.1109/CVPR.2005.80)]
- Coupled PDEs for Non-Rigid Registration and Segmentation. [[PUB](https://doi.org/10.1109/CVPR.2005.115)] [**`oth.`**]
- Dynamosaics: Video Mosaics with Non-Chronological Time. [[PUB](https://doi.org/10.1109/CVPR.2005.137)] [**`oth.`**]
- Efficient Image Matching with Distributions of Local Invariant Features. [[PUB](https://doi.org/10.1109/CVPR.2005.138)] [**`oth.`**]
- Multi-Image Matching Using Multi-Scale Oriented Patches. [[PUB](https://doi.org/10.1109/CVPR.2005.235)]
- Optical Flow Estimation and Segmentation of Multiple Moving Dynamic Textures. [[PUB](https://doi.org/10.1109/CVPR.2005.263)]
- Range Data Registration Using Photometric Features. [[PUB](https://doi.org/10.1109/CVPR.2005.289)] [**`pc.`**]

### ICCV
- A Robust Algorithm for Point Set Registration Using Mixture of Gaussians. [[PUB](https://doi.org/10.1109/ICCV.2005.17)] [**`pc.`**]
- Consistent Segmentation for Optical Flow Estimation. [[PUB](https://doi.org/10.1109/ICCV.2005.61)] [**`oth.`**]
- Deformation Invariant Image Matching. [[PUB](https://doi.org/10.1109/ICCV.2005.67)] [**`oth.`**]
- Efficiently Registering Video into Panoramic Mosaics. [[PUB](https://doi.org/10.1109/ICCV.2005.86)] [**`oth.`**]
- Eliminating Structure and Intensity Misalignment in Image Stitching. [[PUB](https://doi.org/10.1109/ICCV.2005.87)] [**`oth.`**]
- Image Statistics Based on Diffeomorphic Matching. [[PUB](https://doi.org/10.1109/ICCV.2005.118)]
- On the Spatial Statistics of Optical Flow. [[PUB](https://doi.org/10.1109/ICCV.2005.180)]
- Prior-Based Segmentation by Projective Registration and Level Sets. [[PUB](https://doi.org/10.1109/ICCV.2005.192)]
- Registration of Multimodal Fluorescein Images Sequence of the Retina. [[PUB](https://doi.org/10.1109/ICCV.2005.206)]
- The Pyramid Match Kernel: Discriminative Classification with Sets of Image Features. [[PUB](https://doi.org/10.1109/ICCV.2005.239)] [**`medi.`**]

### TPAMI
- Dynamic Trees for Unsupervised Segmentation and Matching of Image Regions. [[PUB](https://doi.org/10.1109/TPAMI.2005.219)]
- Guided-MLESAC: Faster Image Transform Estimation by Using Matching Priors. [[PUB](https://doi.org/10.1109/TPAMI.2005.199)] [**`oth.`**]
- Precision Range Image Registration Using a Robust Surface Interpenetration Measure and Enhanced Genetic Algorithms. [[PUB](https://doi.org/10.1109/TPAMI.2005.108)] [**`pc.`**]
- The Angular Difference Function and Its Application to Image Registration. [[PUB](https://doi.org/10.1109/TPAMI.2005.128)]

### IJCV
- Adaptive Grid Refinement Procedures for Efficient Optical Flow Computation. [[PUB](https://doi.org/10.1023/B:VISI.0000042933.07192.26)] [**`oth.`**]

### TMI
- A Comparison of a Similarity-Based and a Feature-Based 2-D-3-D Registration Method for Neurointerventional Use. [[PUB](https://doi.org/10.1109/TMI.2005.852067)]
- A registration framework for the comparison of mammogram sequences. [[PUB](https://doi.org/10.1109/TMI.2005.848374)] [**`medi.`**]
- A three-dimensional registration method for automated fusion of micro PET-CT-SPECT whole-body images. [[PUB](https://doi.org/10.1109/TMI.2005.848617)]
- Fast generation of digitally reconstructed radiographs using attenuation fields with application to 2D-3D image registration. [[PUB](https://doi.org/10.1109/TMI.2005.856749)]
- Large deformation diffeomorphic metric mapping of vector fields. [[PUB](https://doi.org/10.1109/TMI.2005.853923)] [**`medi.`**]
- Model-based segmentation of medical imagery by matching distributions. [[PUB](https://doi.org/10.1109/TMI.2004.841228)]
- Prospective motion correction of X-ray images for coronary interventions. [[PUB](https://doi.org/10.1109/TMI.2004.839679)]
- Registration-assisted segmentation of real-time 3-D echocardiographic data using deformable models. [[PUB](https://doi.org/10.1109/TMI.2005.852057)]
- Robust nonrigid registration to capture brain shift from intraoperative MRI. [[PUB](https://doi.org/10.1109/TMI.2005.856734)]
- Spatio-temporal nonrigid registration for ultrasound cardiac motion estimation. [[PUB](https://doi.org/10.1109/TMI.2005.852050)]
- Standardized evaluation methodology for 2-D-3-D registration. [[PUB](https://doi.org/10.1109/TMI.2005.853240)]

### MIA
- A non-rigid registration approach for quantifying myocardial contraction in tagged MRI using generalized information measures. [[PUB](https://doi.org/10.1016/j.media.2005.01.005)] [**`medi.`**]
- Efficient multi-modal dense field non-rigid registration: alignment of histological and section images. [[PUB](https://doi.org/10.1016/j.media.2005.04.003)] [**`medi.`**]
- Erratum to: &quot;Validation of dynamic heart models obtained using non-linear registration for virtual reality training, planning, and guidance of minimally invasive cardiac surgeries&quot; [Medical Image Analysis 8 (2004) 387-401]. [[PUB](https://doi.org/10.1016/j.media.2004.12.001)] [**`medi.`**]
- Phase mutual information as a similarity measure for registration. [[PUB](https://doi.org/10.1016/j.media.2005.01.002)]
- Polyrigid and polyaffine transformations: A novel geometrical tool to deal with non-rigid deformations - Application to the registration of histological slices. [[PUB](https://doi.org/10.1016/j.media.2005.04.001)]
- Scale-invariant registration of monocular endoscopic images to CT-scans for sinus surgery. [[PUB](https://doi.org/10.1016/j.media.2005.05.005)] [**`medi.`**]
- Spatio-temporal free-form registration of cardiac MR image sequences. [[PUB](https://doi.org/10.1016/j.media.2005.05.004)] [**`medi.`**]
- Thoracic non-rigid registration combining self-organizing maps and radial basis functions. [[PUB](https://doi.org/10.1016/j.media.2004.09.002)]
- Towards a model of lung biomechanics: pulmonary kinematics via registration of serial lung images. [[PUB](https://doi.org/10.1016/j.media.2005.04.002)] [**`medi.`**]

### MICCAI
- 2D/3D Deformable Registration Using a Hybrid Atlas. [[PUB](https://doi.org/10.1007/11566489_28)] [**`medi.`**]
- 3-D Diffeomorphic Shape Registration on Hippocampal Data Sets. [[PUB](https://doi.org/10.1007/11566489_121)] [**`medi.`**]
- 3D Model-Based Approach to Lung Registration and Prediction of Respiratory Cardiac Motion. [[PUB](https://doi.org/10.1007/11566489_117)] [**`medi.`**]
- A Novel Incremental Technique for Ultrasound to CT Bone Surface Registration Using Unscented Kalman Filtering. [[PUB](https://doi.org/10.1007/11566489_25)]
- A Unifying Approach to Registration, Segmentation, and Intensity Correction. [[PUB](https://doi.org/10.1007/11566465_39)] [**`medi.`**]
- A Variational PDE Based Level Set Method for a Simultaneous Segmentation and Non-rigid Registration. [[PUB](https://doi.org/10.1007/11566465_36)] [**`medi.`**]
- Accurate Image Registration for Quadrature Tomographic Microscopy. [[PUB](https://doi.org/10.1007/11566489_115)] [**`medi.`**]
- Adaptive Subdivision for Hierarchical Non-rigid Registration of Multi-modal Images Using Mutual Information. [[PUB](https://doi.org/10.1007/11566489_120)] [**`medi.`**]
- Articulated Rigid Registration for Serial Lower-Limb Mouse Imaging. [[PUB](https://doi.org/10.1007/11566489_113)] [**`medi.`**]
- Automatic 4-D Registration in Dynamic MR Renography Based on Over-Complete Dyadic Wavelet and Fourier Transforms. [[PUB](https://doi.org/10.1007/11566489_26)] [**`medi.`**]
- Automatic Patient Registration for Port Placement in Minimally Invasixe Endoscopic Surgery. [[PUB](https://doi.org/10.1007/11566489_36)] [**`medi.`**]
- Automatic Registration and Fusion of Ultrasound with CT for Radiotherapy. [[PUB](https://doi.org/10.1007/11566489_38)] [**`medi.`**]
- Automatic Segmentation of the Left Ventricle in 3D SPECT Data by Registration with a Dynamic Anatomic Model. [[PUB](https://doi.org/10.1007/11566465_42)] [**`medi.`**]
- Comparison of Simultaneous and Sequential Two-View Registration for 3D/2D Registration of Vascular Images. [[PUB](https://doi.org/10.1007/11566489_30)] [**`medi.`**]
- Consistent Estimation of Cardiac Motions by 4D Image Registration. [[PUB](https://doi.org/10.1007/11566489_111)] [**`medi.`**]
- Construction of a 4D Statistical Atlas of the Cardiac Anatomy and Its Use in Classification. [[PUB](https://doi.org/10.1007/11566489_50)] [**`medi.`**]
- Cross Validation of Experts Versus Registration Methods for Target Localization in Deep Brain Stimulation. [[PUB](https://doi.org/10.1007/11566465_52)] [**`medi.`**]
- Dynamic 3D Ultrasound and MR Image Registration of the Beating Heart. [[PUB](https://doi.org/10.1007/11566489_22)] [**`medi.`**]
- Elastic Registration of 3D Ultrasound Images. [[PUB](https://doi.org/10.1007/11566465_11)] [**`medi.`**]
- Fast DRR Generation for 2D/3D Registration. [[PUB](https://doi.org/10.1007/11566489_118)]
- Generalised Overlap Measures for Assessment of Pairwise and Groupwise Image Registration and Segmentation. [[PUB](https://doi.org/10.1007/11566465_13)] [**`medi.`**]
- Hybrid Bronchoscope Tracking Using a Magnetic Tracking Sensor and Image Registration. [[PUB](https://doi.org/10.1007/11566489_67)] [**`medi.`**]
- Hybrid Formulation of the Model-Based Non-rigid Registration Problem to Improve Accuracy and Robustness. [[PUB](https://doi.org/10.1007/11566489_37)] [**`medi.`**]
- Incorporating Statistical Measures of Anatomical Variability in Atlas-to-Subject Registration for Conformal Brain Radiotherapy. [[PUB](https://doi.org/10.1007/11566489_114)] [**`medi.`**]
- Inter-breath-hold Registration for the Production of High Resolution Cardiac MR Volumes. [[PUB](https://doi.org/10.1007/11566489_110)] [**`medi.`**]
- Inter-frame Motion Correction for MR Thermometry. [[PUB](https://doi.org/10.1007/11566465_72)] [**`medi.`**]
- Interpolation Artefacts in Non-rigid Registration. [[PUB](https://doi.org/10.1007/11566489_31)] [**`medi.`**]
- Iterative 3D Point-Set Registration Based on Hierarchical Vertex Signature (HVS). [[PUB](https://doi.org/10.1007/11566489_35)] [**`medi.`**]
- Learning Based Non-rigid Multi-modal Image Registration Using Kullback-Leibler Divergence. [[PUB](https://doi.org/10.1007/11566489_32)] [**`medi.`**]
- Learning Best Features for Deformable Registration of MR Brains. [[PUB](https://doi.org/10.1007/11566489_23)] [**`medi.`**]
- Least Biased Target Selection in Probabilistic Atlas Construction. [[PUB](https://doi.org/10.1007/11566489_52)] [**`medi.`**]
- Liver Registration for the Follow-Up of Hepatic Tumors. [[PUB](https://doi.org/10.1007/11566489_20)] [**`medi.`**]
- Mass Preserving Registration for Heart MR Images. [[PUB](https://doi.org/10.1007/11566489_19)] [**`medi.`**]
- Maximum a Posteriori Local Histogram Estimation for Image Registration. [[PUB](https://doi.org/10.1007/11566489_21)] [**`medi.`**]
- Mosaicing of Confocal Microscopic In Vivo Soft Tissue Video Sequences. [[PUB](https://doi.org/10.1007/11566465_93)] [**`medi.`**]
- Multispectral MR to X-Ray Registration of Vertebral Bodies by Generating CT-Like Data. [[PUB](https://doi.org/10.1007/11566489_112)]
- Myocardial Motion Estimation in Tagged MR Sequences by Using alphaMI-Based Non Rigid Registration. [[PUB](https://doi.org/10.1007/11566489_34)] [**`medi.`**]
- Plaque and Stent Artifact Reduction in Subtraction CT Angiography Using Nonrigid Registration and a Volume Penalty. [[PUB](https://doi.org/10.1007/11566489_45)] [**`medi.`**]
- Reconstruction-Based 3D/2D Image Registration. [[PUB](https://doi.org/10.1007/11566489_29)] [**`medi.`**]
- Registration and Integration for Fluoroscopy Device Enhancement. [[PUB](https://doi.org/10.1007/11566465_105)] [**`medi.`**]
- Respiratory Motion Correction in Emission Tomography Image Reconstruction. [[PUB](https://doi.org/10.1007/11566489_46)] [**`medi.`**]
- Riemannian Elasticity: A Statistical Regularization Framework for Non-linear Registration. [[PUB](https://doi.org/10.1007/11566489_116)] [**`medi.`**]
- Robot-Assisted Image-Guided Targeting for Minimally Invasive Neurosurgery: Planning, Registration, and In-vitro Experiment. [[PUB](https://doi.org/10.1007/11566489_17)] [**`medi.`**]
- Self-Calibrating Ultrasound-to-CT Bone Registration. [[PUB](https://doi.org/10.1007/11566465_75)] [**`medi.`**]
- Simultaneous Registration and Segmentation of Anatomical Structures from Brain MRI. [[PUB](https://doi.org/10.1007/11566465_3)] [**`medi.`**]
- Stochastic Inverse Consistency in Medical Image Registration. [[PUB](https://doi.org/10.1007/11566489_24)] [**`medi.`**]
- Tracer Kinetic Model-Driven Registration for Dynamic Contrast Enhanced MRI Time Series. [[PUB](https://doi.org/10.1007/11566465_12)] [**`medi.`**]
- Two-Stage Registration for Real-Time Deformable Compensation Using an Electromagnetic Tracking Device. [[PUB](https://doi.org/10.1007/11566489_122)] [**`medi.`**]
- Unified Point Selection and Surface-Based Registration Using a Particle Filter. [[PUB](https://doi.org/10.1007/11566465_10)] [**`medi.`**]

### IPMI
- A Framework for Registration, Statistical Characterization and Classification of Cortically Constrained Functional Imaging Data. [[PUB](https://doi.org/10.1007/11505730_16)] [**`medi.`**]
- A Novel Parametric Method for Non-rigid Image Registration. [[PUB](https://doi.org/10.1007/11505730_38)] [**`medi.`**]
- A Unified Information-Theoretic Approach to Groupwise Non-rigid Registration and Model Building. [[PUB](https://doi.org/10.1007/11505730_1)] [**`medi.`**]
- Capturing Anatomical Shape Variability Using B-Spline Registration. [[PUB](https://doi.org/10.1007/11505730_48)] [**`medi.`**]
- Construction and Validation of Mean Shape Atlas Templates for Atlas-Based Brain Image Segmentation. [[PUB](https://doi.org/10.1007/11505730_57)] [**`medi.`**]
- Cortical Surface Alignment Using Geometry Driven Multispectral Optical Flow. [[PUB](https://doi.org/10.1007/11505730_40)]
- Diffeomorphic Nonlinear Transformations: A Local Parametric Approach for Image Registration. [[PUB](https://doi.org/10.1007/11505730_15)] [**`medi.`**]
- Inverse Consistent Mapping in 3D Deformable Image Registration: Its Construction and Statistical Properties. [[PUB](https://doi.org/10.1007/11505730_41)] [**`medi.`**]
- Multi-dimensional Mutual Information Based Robust Image Registration Using Maximum Distance-Gradient-Magnitude. [[PUB](https://doi.org/10.1007/11505730_18)] [**`medi.`**]
- Multimodality Image Registration Using an Extensible Information Metric and High Dimensional Histogramming. [[PUB](https://doi.org/10.1007/11505730_60)] [**`medi.`**]
- Robust Nonrigid Multimodal Image Registration Using Local Frequency Maps. [[PUB](https://doi.org/10.1007/11505730_42)] [**`medi.`**]
- Simultaneous Segmentation and Registration of Contrast-Enhanced Breast MRI. [[PUB](https://doi.org/10.1007/11505730_11)] [**`medi.`**]
- Spherical Navigator Registration Using Harmonic Analysis for Prospective Motion Correction. [[PUB](https://doi.org/10.1007/11505730_61)] [**`medi.`**]
- The Role of Non-Overlap in Image Registration. [[PUB](https://doi.org/10.1007/11505730_59)] [**`medi.`**]
- Transitive Inverse-Consistent Manifold Registration. [[PUB](https://doi.org/10.1007/11505730_39)] [**`medi.`**]

### MOBICOM
- Model T: an empirical model for user registration patterns in a campus wireless LAN. [[PUB](https://doi.org/10.1145/1080829.1080848)] [**`data.`**]

## 2004

### CVPR
- Affine Image Registration Using a New Information Metric. [[PUB](https://doi.ieeecomputersociety.org/10.1109/CVPR.2004.27)]
- Covariance-Driven Mosaic Formation from Sparsely-Overlapping Image Sets with Application to Retinal Image Mosaicing. [[PUB](https://doi.ieeecomputersociety.org/10.1109/CVPR.2004.66)] [**`oth.`**]
- Direct Super-Resolution and Registration Using Raw CFA Images. [[PUB](https://doi.ieeecomputersociety.org/10.1109/CVPR.2004.83)]
- Error Analysis for a Navigation Algorithm Based on Optical-Flow and a Digital Terrain Map. [[PUB](https://doi.ieeecomputersociety.org/10.1109/CVPR.2004.94)]
- High Resolution Video Mosaicing with Global Alignment. [[PUB](https://doi.ieeecomputersociety.org/10.1109/CVPR.2004.123)]
- Registration of Diffusion Tensor Images. [[PUB](https://doi.ieeecomputersociety.org/10.1109/CVPR.2004.208)]

### ECCV
- A Correlation-Based Approach to Robust Point Set Registration. [[PUB](https://doi.org/10.1007/978-3-540-24672-5_44)] [**`pc.`**]
- A Topology Preserving Non-rigid Registration Method Using a Symmetric Similarity Function-Application to 3-D Brain Images. [[PUB](https://doi.org/10.1007/978-3-540-24672-5_43)] [**`medi.`**]
- Generalized Histogram: Empirical Optimization of Low Dimensional Features for Image Matching. [[PUB](https://doi.org/10.1007/978-3-540-24672-5_17)] [**`oth.`**]
- Groupwise Diffeomorphic Non-rigid Registration for Automatic Model Building. [[PUB](https://doi.org/10.1007/978-3-540-24673-2_26)]
- High Accuracy Optical Flow Estimation Based on a Theory for Warping. [[PUB](https://doi.org/10.1007/978-3-540-24673-2_3)] [**`oth.`**]
- Matching Tensors for Automatic Correspondence and Registration. [[PUB](https://doi.org/10.1007/978-3-540-24671-8_39)]
- On Refractive Optical Flow. [[PUB](https://doi.org/10.1007/978-3-540-24671-8_38)] [**`oth.`**]
- Seamless Image Stitching in the Gradient Domain. [[PUB](https://doi.org/10.1007/978-3-540-24673-2_31)] [**`oth.`**]
- Stitching and Reconstruction of Linear-Pushbroom Panoramic Images for Planar Scenes. [[PUB](https://doi.org/10.1007/978-3-540-24671-8_15)] [**`oth.`**]

### AAAI
- Visual Odometry Using Commodity Optical Flow. [[PUB](http://www.aaai.org/Library/AAAI/2004/aaai04-152.php)] [**`oth.`**]

### TPAMI
- Generalized Parallel-Perspective Stereo Mosaics from Airborne Video. [[PUB](https://doi.org/10.1109/TPAMI.2004.1262190)]
- Point Matching under Large Image Deformations and Illumination Changes. [[PUB](https://doi.org/10.1109/TPAMI.2004.2)] [**`oth.`**]

### IJCV
- A Probabilistic Criterion to Detect Rigid Point Matches Between Two Images and Estimate the Fundamental Matrix. [[PUB](https://doi.org/10.1023/B:VISI.0000013094.38752.54)] [**`oth.`**]
- Constraint Based Region Matching for Image Retrieval. [[PUB](https://doi.org/10.1023/B:VISI.0000004831.53436.88)]
- Optimal Mass Transport for Registration and Warping. [[PUB](https://doi.org/10.1023/B:VISI.0000036836.66311.97)]

### TMI
- Analysis of 3-D myocardial motion in tagged MR images using nonrigid image registration. [[PUB](https://doi.org/10.1109/TMI.2004.834607)]
- Constructing diffeomorphic representations for the groupwise analysis of nonrigid registrations of medical images. [[PUB](https://doi.org/10.1109/TMI.2004.831228)]
- f-information measures in medical image registration. [[PUB](https://doi.org/10.1109/TMI.2004.836872)] [**`medi.`**]
- Improvement of depth position in 2-D/3-D registration of knee implants using single-plane fluoroscopy. [[PUB](https://doi.org/10.1109/TMI.2004.826051)] [**`medi.`**]
- Intensity-based image registration using robust correlation coefficients. [[PUB](https://doi.org/10.1109/TMI.2004.835313)] [**`medi.`**]
- Long bone panoramas from fluoroscopic X-ray images. [[PUB](https://doi.org/10.1109/TMI.2003.819931)] [**`medi.`**]
- Multimodal registration of retinal images using self organizing maps. [[PUB](https://doi.org/10.1109/TMI.2004.836547)] [**`medi.`**]
- Predictive cardiac motion modeling and correction with partial least squares regression. [[PUB](https://doi.org/10.1109/TMI.2004.834622)] [**`medi.`**]
- Registration of real-time 3-D ultrasound images of the heart for novel 3-D stress echocardiography. [[PUB](https://doi.org/10.1109/TMI.2004.830527)] [**`medi.`**]
- Registration-based interpolation. [[PUB](https://doi.org/10.1109/TMI.2004.828352)] [**`medi.`**]
- Spatial transformation of motion and deformation fields using nonrigid registration. [[PUB](https://doi.org/10.1109/TMI.2004.828681)]

### MIA
- Adaptive registration using local information measures. [[PUB](https://doi.org/10.1016/j.media.2004.03.001)]
- Grid powered nonlinear image registration with locally adaptive regularization. [[PUB](https://doi.org/10.1016/j.media.2004.06.010)]
- Registration of freehand 3D ultrasound and magnetic resonance liver images. [[PUB](https://doi.org/10.1016/j.media.2003.07.003)] [**`medi.`**]
- Registration of medical images using an interpolated closest point transform: method and validation. [[PUB](https://doi.org/10.1016/j.media.2004.01.002)] [**`medi.`**]
- Validation of dynamic heart models obtained using non-linear registration for virtual reality training, planning, and guidance of minimally invasive cardiac surgeries. [[PUB](https://doi.org/10.1016/j.media.2004.06.014)] [**`medi.`**]

### MICCAI
- 3D/4D Cardiac Segmentation Using Active Appearance Models, Non-rigid Registration, and the Insight Toolkit. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_51)] [**`medi.`**]
- : Multi-subject Registration for Unbiased Statistical Atlas Construction. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_80)] [**`medi.`**]
- A Framework for Detailed Objective Comparison of Non-rigid Registration Algorithms in Neuroimaging. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_83)] [**`medi.`**]
- An Uncertainty-Driven Hybrid of Intensity-Based and Feature-Based Registration with Application to Retinal and Lung CT Images. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_106)] [**`medi.`**]
- Automatic Estimation of Error in Voxel-Based Registration. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_100)]
- Comparison of Different Global and Local Automatic Registration Schemes: An Application to Retinal Images. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_99)] [**`medi.`**]
- Construction of a Brain Template from MR Images Using State-of-the-Art Registration and Segmentation Techniques. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_85)] [**`medi.`**]
- Contrast-Invariant Registration of Cardiac and Renal MR Perfusion Images. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_110)] [**`medi.`**]
- Control System for MR-Guided Cryotherapy - Short-Term Prediction of Therapy Boundary Using Automatic Segmentation and 3D Optical Flow. [[PUB](https://doi.org/10.1007/978-3-540-30136-3_67)]
- Correction of Accidental Patient Motion for Online MR Thermometry. [[PUB](https://doi.org/10.1007/978-3-540-30136-3_78)] [**`medi.`**]
- Deformable Registration of Tumor-Diseased Brain Images. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_88)] [**`medi.`**]
- Determination of Aortic Distensibility Using Non-rigid Registration of Cine MR Images. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_92)] [**`medi.`**]
- Estimating Mechanical Brain Tissue Properties with Simulation and Registration. [[PUB](https://doi.org/10.1007/978-3-540-30136-3_35)] [**`medi.`**]
- Evaluation of Registration of Ictal SPECT/MRI Data Using Statistical Similarity Methods. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_84)] [**`medi.`**]
- Fast and Accurate Bronchoscope Tracking Using Image Registration and Motion Prediction. [[PUB](https://doi.org/10.1007/978-3-540-30136-3_68)] [**`medi.`**]
- Fast Non-linear Elastic Registration in 2D Medical Image. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_79)] [**`medi.`**]
- Fast Rigid 2D-2D Multimodal Registration. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_108)] [**`medi.`**]
- Hardware-Assisted 2D/3D Intensity-Based Registration for Assessing Patellar Tracking. [[PUB](https://doi.org/10.1007/978-3-540-30136-3_153)] [**`medi.`**]
- Image Registration by Hierarchical Matching of Local Spatial Intensity Histograms. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_71)] [**`medi.`**]
- Improved Motion Correction in fMRI by Joint Mapping of Slices into an Anatomical Volume. [[PUB](https://doi.org/10.1007/978-3-540-30136-3_91)] [**`medi.`**]
- Improved Non-rigid Registration of Prostate MRI. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_103)] [**`medi.`**]
- Improved Regional Analysis of Oxygen-Enhanced Lung MR Imaging Using Image Registration. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_105)] [**`medi.`**]
- Integrated Intensity and Point-Feature Nonrigid Registration. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_93)] [**`medi.`**]
- Mapping Template Heart Models to Patient Data Using Image Registration. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_82)] [**`medi.`**]
- Motion Correction in fMRI by Mapping Slice-to-Volume with Concurrent Field-Inhomogeneity Correction. [[PUB](https://doi.org/10.1007/978-3-540-30136-3_92)] [**`medi.`**]
- Multiresolution Image Registration Based on Kullback-Leibler Distance. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_73)] [**`medi.`**]
- Non-rigid Atlas to Subject Registration with Pathologies for Conformal Brain Radiotherapy. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_86)] [**`medi.`**]
- Non-rigid Atlas-to-Image Registration by Minimization of Class-Conditional Image Entropy. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_91)] [**`medi.`**]
- Non-rigid Multimodal Image Registration Using Local Phase. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_96)] [**`medi.`**]
- Nonrigid Image Registration Using Free-Form Deformations with a Local Rigidity Constraint. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_78)] [**`medi.`**]
- Parallel Optimization Approaches for Medical Image Registration. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_95)] [**`medi.`**]
- Portal Vein Registration for the Follow-Up of Hepatic Tumours. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_107)] [**`medi.`**]
- Precalibration Versus 2D-3D Registration for 3D Guide Wire Display in Endovascular Interventions. [[PUB](https://doi.org/10.1007/978-3-540-30136-3_71)]
- Profile Scale-Spaces for Multiscale Image Match. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_22)] [**`medi.`**]
- Progressive Attenuation Fields: Fast 2D-3D Image Registration Without Precomputation. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_77)] [**`medi.`**]
- Registration Using Segment Intensity Remapping and Mutual Information. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_98)] [**`medi.`**]
- Registration-Based Interpolation Using a High-Resolution Image for Guidance. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_68)] [**`medi.`**]
- Rigid and Deformable Vasculature-to-Image Registration: A Hierarchical Approach. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_101)] [**`medi.`**]
- Rigid Registration of Freehand 3D Ultrasound and CT-Scan Kidney Images. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_102)] [**`medi.`**]
- Robot-Assisted Distal Locking of Long Bone Intramedullary Nails: Localization, Registration, and In Vitro Experiments. [[PUB](https://doi.org/10.1007/978-3-540-30136-3_8)] [**`medi.`**]
- Robust Generalized Total Least Squares Iterative Closest Point Registration. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_29)]
- Simultaneous Segmentation and Registration for Medical Image. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_81)] [**`medi.`**]
- Spatial-Stiffness Analysis of Surface-Based Registration. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_76)] [**`medi.`**]
- Standardized Evaluation of 2D-3D Registration. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_70)]
- Surface-Based Registration with a Particle Filter. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_69)] [**`medi.`**]
- Texture Based Mammogram Registration Using Geodesic Interpolating Splines. [[PUB](https://doi.org/10.1007/978-3-540-30136-3_138)] [**`medi.`**]
- Ventricle Registration for Inter-subject White Matter Lesion Analysis. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_87)] [**`medi.`**]
- Volume Preserving Image Registration. [[PUB](https://doi.org/10.1007/978-3-540-30135-6_72)]

### MM
- Detecting image near-duplicate by stochastic attributed relational graph matching with learning. [[PUB](https://doi.org/10.1145/1027527.1027730)]

## 2003

### CVPR
- Automated Feature-Based Range Registration of Urban Scenes of Large Scale. [[PUB](https://doi.org/10.1109/CVPR.2003.1211516)] [**`pc.`**]
- Implicit similarity: a new approach to multi-sensor image registration. [[PUB](https://doi.org/10.1109/CVPR.2003.1211514)]
- Multi-modal image registration by minimizing Kullback-Leibler distance between expected and observed joint class histograms. [[PUB](https://doi.org/10.1109/CVPR.2003.1211518)]
- Word Image Matching Using Dynamic Time Warping. [[PUB](https://doi.org/10.1109/CVPR.2003.1211511)] [**`oth.`**]

### ICCV
- Assessing Accuracy Factors in Deformable 2D/3D Medical Image Registration Using a Statistical Pelvis Model. [[PUB](https://doi.org/10.1109/ICCV.2003.1238644)]
- Bayesian Clustering of Optical Flow Fields. [[PUB](https://doi.org/10.1109/ICCV.2003.1238470)]
- Fast Intensity-based 2D-3D Image Registration of Clinical Data Using Light Fields. [[PUB](https://doi.org/10.1109/ICCV.2003.1238376)]
- Image Registration with Global and Local Luminance Alignment. [[PUB](https://doi.org/10.1109/ICCV.2003.1238331)]
- Variable Bandwidth QMDPE and Its Application in Robust Optical Flow Estimation. [[PUB](https://doi.org/10.1109/ICCV.2003.1238337)] [**`oth.`**]

### IJCAI
- An Extension of the ICP Algorithm for Modeling Nonrigid Objects with Mobile Robots. [[PUB](http://ijcai.org/Proceedings/03/Papers/132.pdf)] [**`pc.`**]

### TPAMI
- A Condition Number for Point Matching with Application to Registration and Postregistration Error Estimation. [[PUB](https://doi.org/10.1109/TPAMI.2003.1240118)]
- Document Image Recognition Based on Template Matching of Component Block Projections. [[PUB](https://doi.org/10.1109/TPAMI.2003.1227996)]
- Estimating Piecewise-Smooth Optical Flow with Global Matching and Graduated Optimization. [[PUB](https://doi.org/10.1109/TPAMI.2003.1251156)] [**`oth.`**]
- Frame-Rate Spatial Referencing Based on Invariant Indexing and Alignment with Application to Online Retinal Image Registration. [[PUB](https://doi.org/10.1109/TPAMI.2003.1182101)]
- Outlier Modeling in Image Matching. [[PUB](https://doi.org/10.1109/TPAMI.2003.1182094)]

### IJCV
- Deformotion: Deforming Motion, Shape Average and the Joint Registration and Approximation of Structures in Images. [[PUB](https://doi.org/10.1023/A:1023048024042)]
- Guest Editorial-Medial &amp; Medical: A Good Match for Image Analysis. [[PUB](https://doi.org/10.1023/A:1026198015379)] [**`medi.`**]
- Registration and Analysis of Vascular Images. [[PUB](https://doi.org/10.1023/A:1026126900358)]

### TMI
- 3-D/2-D Registration of CT and MR to X-ray Images. [[PUB](https://doi.org/10.1109/TMI.2003.819277)] [**`medi.`**]
- A Comparison of Methods for Mammogram Registration. [[PUB](https://doi.org/10.1109/TMI.2003.819273)] [**`medi.`**]
- A Penalized-Likelihood Image Reconstruction Method for Emission Tomography, Compared to Post-Smoothed Maximum-Likelihood with Matched Spatial Resolution. [[PUB](https://doi.org/10.1109/TMI.2003.816960)] [**`medi.`**]
- A registration-based approach to quantify Flow-Mediated Dilation (FMD) of the brachial artery in ultrasound image sequences. [[PUB](https://doi.org/10.1109/TMI.2003.819278)] [**`medi.`**]
- A robust method for registration of three-dimensional knee implant models to two-dimensional fluoroscopy images. [[PUB](https://doi.org/10.1109/TMI.2003.820027)] [**`medi.`**]
- Automatic Construction of 3D Statistical Deformation Models of the Brain using Non-Rigid Registration. [[PUB](https://doi.org/10.1109/TMI.2003.815865)]
- Construction of an Abdominal Probabilistic Atlas and its Application in Segmentation. [[PUB](https://doi.org/10.1109/TMI.2003.809139)] [**`medi.`**]
- Correction of &quot;Interpolation Artifacts in Multimodality Image Registration Based on Maximization of Mutual Information&quot;. [[PUB](https://doi.org/10.1109/TMI.2003.817660)] [**`medi.`**]
- Cortical Surface Registration for Image-Guided Neurosurgery Using Laser-Range Scanning. [[PUB](https://doi.org/10.1109/TMI.2003.815868)]
- Coupling Dense and Landmark-based Approaches for Non Rigid Registration. [[PUB](https://doi.org/10.1109/TMI.2002.808365)] [**`medi.`**]
- Elastic Registration in the Presence of Intensity Variations. [[PUB](https://doi.org/10.1109/TMI.2003.815069)] [**`medi.`**]
- Entropy-Based, Dual-Portal-to-3DCT Registration Incorporating Pixel Correlation. [[PUB](https://doi.org/10.1109/TMI.2002.806430)] [**`medi.`**]
- Further Analysis of Interpolation Effects in Mutual Information-Based Image Registration. [[PUB](https://doi.org/10.1109/TMI.2003.816957)] [**`medi.`**]
- Gradient-Based 2D/3D Rigid Registration of Fluoroscopic X-ray to CT. [[PUB](https://doi.org/10.1109/TMI.2003.819288)] [**`medi.`**]
- Image Registration. [[PUB](https://doi.org/10.1109/TMI.2003.819272)] [**`medi.`**]
- Incorporating a Measure of Local Scale in Voxel-Based 3D Image Registration. [[PUB](https://doi.org/10.1109/TMI.2002.808358)]
- Intensity based 2D-3D registration of cerebral angiograms. [[PUB](https://doi.org/10.1109/TMI.2003.819283)]
- Interpolation Artifacts in Multimodality Image Registration Based on Maximization of Mutual Information. [[PUB](https://doi.org/10.1109/TMI.2003.815077)]
- Mutual Information Based CT-MR Brain Image Registration Using Generalized Partial Volume Joint Histogram Estimation. [[PUB](https://doi.org/10.1109/TMI.2003.816949)] [**`medi.`**]
- Mutual Information Based Registration of Medical Images: A Survey. [[PUB](https://doi.org/10.1109/TMI.2003.815867)]
- PET-CT Image Registration in the Chest Using Free-form Deformations. [[PUB](https://doi.org/10.1109/TMI.2003.809072)] [**`medi.`**]
- Practical Aspects of a Data-Driven Motion Correction Approach for Brain SPECT. [[PUB](https://doi.org/10.1109/TMI.2003.814790)] [**`medi.`**]
- Rapid Registration for Wide Field-of-View Freehand 3D Ultrasound. [[PUB](https://doi.org/10.1109/TMI.2003.819279)] [**`medi.`**]
- Registration and Fusion of Retinal Images - An Evaluation Study. [[PUB](https://doi.org/10.1109/TMI.2003.812263)] [**`medi.`**]
- Registration and tracking to integrate x-ray and MR images in an XMR facility. [[PUB](https://doi.org/10.1109/TMI.2003.819275)] [**`medi.`**]
- Simultaneous Registration and Activation Detection for fMRI. [[PUB](https://doi.org/10.1109/TMI.2003.819294)] [**`medi.`**]
- Slice to Volume Registration and its Potential Application to Interventional MRI Guided Radiofrequency Thermal Ablation of Prostate Cancer. [[PUB](https://doi.org/10.1109/TMI.2003.809078)]
- The Adaptive Bases Algorithm for Intensity Based Nonrigid Image Registration. [[PUB](https://doi.org/10.1109/TMI.2003.819299)]
- The Dual Bootstrap Iterative Closest Point Algorithm with Application to Retinal Image Registration. [[PUB](https://doi.org/10.1109/TMI.2003.819276)]
- Validation of Non-Rigid Image Registration sing Finite Element Methods: Application to Breast MR Images. [[PUB](https://doi.org/10.1109/TMI.2002.808367)]
- Volume Registration Using Needle Paths and Point Landmarks for Evaluation of Interventional MRI Treatments. [[PUB](https://doi.org/10.1109/TMI.2003.812246)]
- Volume-Preserving Non-Rigid Registration of MR Breast Images Using Free-Form Deformation with an Incompressibility Constraint. [[PUB](https://doi.org/10.1109/TMI.2003.814791)] [**`medi.`**]

### MIA
- A similarity measure for nonrigid volume registration using known joint distribution of targeted tissue: Application to dynamic CT data of the liver. [[PUB](https://doi.org/10.1016/S1361-8415(03)00036-7)]. [**`medi.`**]
- A unified non-rigid feature registration method for brain mapping. [[PUB](https://doi.org/10.1016/S1361-8415(02)00102-0)]. [**`medi.`**]
- MAP MRF joint segmentation and registration of medical images. [[PUB](https://doi.org/10.1016/S1361-8415(03)00067-7)]. [**`medi.`**]
- Robust registration for computer-integrated orthopedic surgery: Laboratory validation and clinical experience. [[PUB](https://doi.org/10.1016/S1361-8415(02)00133-0)]. [**`medi.`**]

### MICCAI
- 2-D to 3-D Refinement of Post Mortem Optical and MRI Co-registration. [[PUB](https://doi.org/10.1007/978-3-540-39903-2_114)] [**`medi.`**]
- 3D Elastic Registration of Vessel Lumen from IVUS Data on Biplane Angiography. [[PUB](https://doi.org/10.1007/978-3-540-39899-8_38)] [**`medi.`**]
- A Spatial-Stiffness Analysis of Fiducial Registration Accuracy. [[PUB](https://doi.org/10.1007/978-3-540-39899-8_45)] [**`medi.`**]
- A Topology Preserving Method for 3-D Non-rigid Brain Image Registration. [[PUB](https://doi.org/10.1007/978-3-540-39903-2_131)] [**`medi.`**]
- Anatomically Guided Registration of Whole Body Mouse MR Images. [[PUB](https://doi.org/10.1007/978-3-540-39903-2_106)] [**`medi.`**]
- Application of XMR 2D-3D Registration to Cardiac Interventional Guidance. [[PUB](https://doi.org/10.1007/978-3-540-39899-8_37)]
- Automated Segmentation of 3D US Prostate Images Using Statistical Texture-Based Matching Method. [[PUB](https://doi.org/10.1007/978-3-540-39899-8_84)] [**`medi.`**]
- Comparison of Local External Force Functions for Non-rigid Registration of 3D Medical Images. [[PUB](https://doi.org/10.1007/978-3-540-39903-2_100)] [**`medi.`**]
- Comparison of Registration Procedures of the Tibia in Robot-Assisted Total Knee Arthroplasty. [[PUB](https://doi.org/10.1007/978-3-540-39899-8_23)] [**`medi.`**]
- Computing 3D Non-rigid Brain Registration Using Extended Robust Point Matching for Composite Multisubject fMRI Analysis. [[PUB](https://doi.org/10.1007/978-3-540-39903-2_96)] [**`medi.`**]
- Cortical Shift Tracking Using a Laser Range Scanner and Deformable Registration Methods. [[PUB](https://doi.org/10.1007/978-3-540-39903-2_21)]
- Deformable Registration of Cortical Structures via Hybrid Volumetric and Surface Warping. [[PUB](https://doi.org/10.1007/978-3-540-39903-2_95)] [**`medi.`**]
- Design and Implementation of Parallel Nonrigid Image Registration Using Off-the-Shelf Supercomputers. [[PUB](https://doi.org/10.1007/978-3-540-39899-8_41)] [**`medi.`**]
- Determining Epicardial Surface Motion Using Elastic Registration: Towards Virtual Reality Guidance of Minimally Invasive Cardiac Interventions. [[PUB](https://doi.org/10.1007/978-3-540-39899-8_88)] [**`medi.`**]
- Disease-Oriented Evaluation of Dual-Bootstrap Retinal Image Registration. [[PUB](https://doi.org/10.1007/978-3-540-39899-8_92)] [**`medi.`**]
- Effective Intensity-Based 2D/3D Rigid Registration between Fluoroscopic X-Ray and CT. [[PUB](https://doi.org/10.1007/978-3-540-39899-8_44)] [**`medi.`**]
- Geostatistical Medical Image Registration. [[PUB](https://doi.org/10.1007/978-3-540-39903-2_109)] [**`medi.`**]
- Grid Enabled Non-rigid Registration with a Dense Transformation and a priori Information. [[PUB](https://doi.org/10.1007/978-3-540-39903-2_98)] [**`medi.`**]
- Grid Refinement in Adaptive Non-rigid Registration. [[PUB](https://doi.org/10.1007/978-3-540-39903-2_97)] [**`medi.`**]
- Groupwise Non-rigid Registration Using Polyharmonic Clamped-Plate Splines. [[PUB](https://doi.org/10.1007/978-3-540-39903-2_94)] [**`medi.`**]
- Image Registration and Fusion for Interventional MRI Guided Thermal Ablation of the Prostate Cancer. [[PUB](https://doi.org/10.1007/978-3-540-39903-2_45)] [**`medi.`**]
- Integration of Projection Profile Matching into Clinical MR Scanner System for Real-Time Organ Tracking and Image Registration. [[PUB](https://doi.org/10.1007/978-3-540-39903-2_39)] [**`medi.`**]
- Intensity-Based 2D-3D Spine Image Registration Incorporating One Fiducial Marker. [[PUB](https://doi.org/10.1007/978-3-540-39899-8_36)] [**`medi.`**]
- Iterating Registration and Activation Detection to Overcome Activation Bias in fMRI Motion Estimates. [[PUB](https://doi.org/10.1007/978-3-540-39903-2_108)] [**`medi.`**]
- Lung Deformation Estimation with Non-rigid Registration for Radiotherapy Treatment. [[PUB](https://doi.org/10.1007/978-3-540-39899-8_94)] [**`medi.`**]
- Multiresolution Biomedical Image Registration Using Generalized Information Measures. [[PUB](https://doi.org/10.1007/978-3-540-39903-2_103)] [**`medi.`**]
- New Image Similarity Measure for Bronchoscope Tracking Based on Image Registration. [[PUB](https://doi.org/10.1007/978-3-540-39899-8_50)] [**`medi.`**]
- Non-rigid Registration of 3D Ultrasound Images of Brain Tumours Acquired during Neurosurgery. [[PUB](https://doi.org/10.1007/978-3-540-39903-2_50)] [**`medi.`**]
- Polyrigid and Polyaffine Transformations: A New Class of Diffeomorphisms for Locally Rigid or Affine Registration. [[PUB](https://doi.org/10.1007/978-3-540-39903-2_101)]
- pq-Space Based 2D/3D Registration for Endoscope Tracking. [[PUB](https://doi.org/10.1007/978-3-540-39899-8_39)]
- Registration of Organ Surface with Intra-operative 3D Ultrasound Image Using Genetic Algorithm. [[PUB](https://doi.org/10.1007/978-3-540-39899-8_48)] [**`medi.`**]
- Registration, Matching, and Data Fusion in 2D/3D Medical Imaging: Application to DSA and MRA. [[PUB](https://doi.org/10.1007/978-3-540-39899-8_95)] [**`medi.`**]
- Segmentation, Registration, and Deformation Analysis of 3D MR Images of Mice. [[PUB](https://doi.org/10.1007/978-3-540-39903-2_107)] [**`medi.`**]
- Support Vector Machine Density Estimator as a Generalized Parzen Windows Estimator for Mutual Information based Image Registration. [[PUB](https://doi.org/10.1007/978-3-540-39903-2_104)] [**`medi.`**]
- Temporal Lobe Epilepsy Lateralization Based on MR Image Intensity and Registration Features. [[PUB](https://doi.org/10.1007/978-3-540-39899-8_46)] [**`medi.`**]
- Tissue-Based Affine Registration of Brain Images to form a Vascular Density Atlas. [[PUB](https://doi.org/10.1007/978-3-540-39903-2_2)] [**`medi.`**]
- Vascular Atlas Formation Using a Vessel-to-Image Affine Registration Method. [[PUB](https://doi.org/10.1007/978-3-540-39899-8_42)] [**`medi.`**]

### IPMI
- A Unified Statistical and Information Theoretic Framework for Multi-modal Image Registration. [[PUB](https://doi.org/10.1007/978-3-540-45087-0_31)] [**`medi.`**]
- A View-Based Approach to Registration: Theory and Application to Vascular Image Registration. [[PUB](https://doi.org/10.1007/978-3-540-45087-0_40)] [**`medi.`**]
- Bayesian Multimodality Non-rigid Image Registration via Conditional Density Estimation. [[PUB](https://doi.org/10.1007/978-3-540-45087-0_42)] [**`medi.`**]
- Constructing Diffeomorphic Representations of Non-rigid Registrations of Medical Images. [[PUB](https://doi.org/10.1007/978-3-540-45087-0_35)] [**`medi.`**]
- Construction of a Statistical Model for Cardiac Motion Analysis Using Nonrigid Image Registration. [[PUB](https://doi.org/10.1007/978-3-540-45087-0_50)] [**`medi.`**]
- Gray Scale Registration of Mammograms Using a Model of Image Acquisition. [[PUB](https://doi.org/10.1007/978-3-540-45087-0_34)] [**`medi.`**]
- Improving Appearance Model Matching Using Local Image Structure. [[PUB](https://doi.org/10.1007/978-3-540-45087-0_22)] [**`medi.`**]
- Information Theoretic Similarity Measures in Non-rigid Registration. [[PUB](https://doi.org/10.1007/978-3-540-45087-0_32)] [**`medi.`**]
- Large Deformation Inverse Consistent Elastic Image Registration. [[PUB](https://doi.org/10.1007/978-3-540-45087-0_37)] [**`medi.`**]
- Non-rigid Image Registration Using a Statistical Spline Deformation Model. [[PUB](https://doi.org/10.1007/978-3-540-45087-0_39)] [**`medi.`**]
- Topology Preservation and Regularity in Estimated Deformation Fields. [[PUB](https://doi.org/10.1007/978-3-540-45087-0_36)]
- Velocity Estimation in Ultrasound Images: A Block Matching Approach. [[PUB](https://doi.org/10.1007/978-3-540-45087-0_49)] [**`medi.`**]

### INFOCOM
- Paging and Registration in Cellular Networks: Jointly Optimal Policies an d an Iterative Algorithm. [[PUB](https://doi.org/10.1109/INFCOM.2003.1208703)]

## 2002

### ECCV
- A New Image Registration Technique with Free Boundary Constraints: Application to Mammography. [[PUB](https://doi.org/10.1007/3-540-47979-1_36)] [**`medi.`**]
- Coarse Registration of Surface Patches with Local Symmetries. [[PUB](https://doi.org/10.1007/3-540-47967-8_38)]
- DEFORMOTION: Deforming Motion, Shape Average and the Joint Registration and Segmentation of Images. [[PUB](https://doi.org/10.1007/3-540-47977-5_3)]
- Image Registration for Foveated Omnidirectional Sensing. [[PUB](https://doi.org/10.1007/3-540-47979-1_41)]
- Is Super-Resolution with Optical Flow Feasible?. [[PUB](https://doi.org/10.1007/3-540-47969-4_40)] [**`oth.`**]
- Matching Distance Functions: A Shape-to-Area Variational Approach for Global-to-Local Registration. [[PUB](https://doi.org/10.1007/3-540-47967-8_52)]
- Model Acquisition by Registration of Multiple Acoustic Range Views. [[PUB](https://doi.org/10.1007/3-540-47967-8_54)]
- Multi-scale EM-ICP: A Fast and Robust Approach for Surface Registration. [[PUB](https://doi.org/10.1007/3-540-47979-1_28)] [**`pc.`**]
- Multi-view Matching for Unordered Image Sets, or &quot;How Do I Organize My Holiday Snaps?&quot;. [[PUB](https://doi.org/10.1007/3-540-47969-4_28)]
- Multiview Registration of 3D Scenes by Minimizing Error between Coordinate Frames. [[PUB](https://doi.org/10.1007/3-540-47967-8_39)]
- Registration Assisted Image Smoothing and Segmentation. [[PUB](https://doi.org/10.1007/3-540-47979-1_37)]
- Symmetrical Dense Optical Flow Estimation with Occlusions Detection. [[PUB](https://doi.org/10.1007/3-540-47969-4_48)] [**`oth.`**]
- The Localized Consistency Principle for Image Matching under Non-uniform Illumination Variation and Affine Distortion. [[PUB](https://doi.org/10.1007/3-540-47969-4_14)] [**`oth.`**]
- Video Summaries through Mosaic-Based Shot and Scene Clustering. [[PUB](https://doi.org/10.1007/3-540-47979-1_26)] [**`oth.`**]

### TPAMI
- A Feature-Based Technique for Joint Linear Estimation of High-Order Image-to-Mosaic Transformations: Mosaicing the Curved Human Retina. [[PUB](https://doi.org/10.1109/34.990145)] [**`oth.`**]
- A Frequency Domain Technique for Range Data Registration. [[PUB](https://doi.org/10.1109/TPAMI.2002.1046160)] [**`pc.`**]
- A Region-Based Fuzzy Feature Matching Approach to Content-Based Image Retrieval. [[PUB](https://doi.org/10.1109/TPAMI.2002.1033216)]
- Adjusting Shape Parameters Using Model-Based Optical Flow Residuals. [[PUB](https://doi.org/10.1109/TPAMI.2002.1008387)] [**`oth.`**]
- ICP Registration Using Invariant Features. [[PUB](https://doi.org/10.1109/34.982886)] [**`pc.`**]
- Match Propagation for Image-Based Modeling and Rendering. [[PUB](https://doi.org/10.1109/TPAMI.2002.1023810)]
- Maximum-Likelihood Image Matching. [[PUB](https://doi.org/10.1109/TPAMI.2002.1008392)] [**`oth.`**]
- Optical Flow in Log-Mapped Image Plane-A New Approach. [[PUB](https://doi.org/10.1109/34.982889)] [**`oth.`**]
- Surfacing Signatures: An Orientation Independent Free-Form Surface Representation Scheme for the Purpose of Objects Registration and Matching. [[PUB](https://doi.org/10.1109/TPAMI.2002.1023806)] [**`medi.`**]

### IJCV
- Correction to Construction of Panoramic Image Mosaics with Global and Local Alignment. [[PUB](https://doi.org/10.1023/A:1016051024520)] [**`oth.`**]
- Variational Methods for Multimodal Image Matching. [[PUB](https://doi.org/10.1023/A:1020830525823)] [**`oth.`**]

### TMI
- A Review of Cardiac Image Registration Methods. [[PUB](https://doi.org/10.1109/TMI.2002.804441)]
- Automatic Fusion of Freehand Endoscopic Brain Images to Three-Dimensional Surfaces: Creating Stereoscopic Panoramas. [[PUB](https://doi.org/10.1109/42.981231)]
- Computational Cost of Non-Rigid Registration Algorithms Based on Fluid Dynamics. [[PUB](https://doi.org/10.1109/TMI.2002.803113)] [**`medi.`**]
- Consistent Landmark and Intensity-based Image Registration. [[PUB](https://doi.org/10.1109/TMI.2002.1009381)] [**`medi.`**]
- HAMMER: Heirarchical Attribute Matching Mechanism for Elastic Registration. [**`medi.`**] [**`pc.`**]
- Local Frequency Representations for Robust Multimodal Image Registration. [[PUB](https://doi.org/10.1109/TMI.2002.1009382)]
- Method for Three Dimensional Data Registration from Disparate Imaging Modalities. [[PUB](https://doi.org/10.1109/TMI.2002.806320)] [**`medi.`**]
- Model Evaluation and Calibration for Prospective Respiratory Motion Correction in Coronary MR Angiography Based on 3D Image Registration. [[PUB](https://doi.org/10.1109/TMI.2002.804428)]
- Mutual Information-Based Rigid and Nonrigid Registration of Ultrasound Volumes. [[PUB](https://doi.org/10.1109/42.981230)]
- Non-rigid registration of 3-D free-hand ultrasound images of the breast. [[PUB](https://doi.org/10.1109/TMI.2002.1000264)]
- Phase-Based Multidimensional Volume Registration. [[PUB](https://doi.org/10.1109/TMI.2002.806581)] [**`medi.`**]
- Quantification of Small Cerebral Ventricular Volume Changes in Treated Growth Hormone Patients using Non-Rigid Registration. [[PUB](https://doi.org/10.1109/TMI.2002.806281)]
- Rapid Elastic Image Registration for 3D Ultrasound. [[PUB](https://doi.org/10.1109/TMI.2002.806424)] [**`medi.`**]
- Volume Image Registration by Cross-Entropy Optimization. [[PUB](https://doi.org/10.1109/42.993135)]
- What is the best similarity measure for motion correction in fMRI time series?. [[PUB](https://doi.org/10.1109/TMI.2002.1009383)] [**`medi.`**]

### MIA
- Nonrigid registration of 3D tensor medical data. [[PUB](https://doi.org/10.1016/S1361-8415(02)00055-5)]. [**`medi.`**]
- Serial registration of intraoperative MR images of the brain. [[PUB](https://doi.org/10.1016/S1361-8415(02)00060-9)]. [**`medi.`**]
- Tracking of a bronchoscope using epipolar geometry analysis and intensity-based image registration of real and virtual endoscopic images. [[PUB](https://doi.org/10.1016/S1361-8415(02)00089-0)]. [**`oth.`**]

### MICCAI
- &quot;Gold Standard&quot; 2D/3D Registration of X-Ray to CT and MR Images. [[PUB](https://doi.org/10.1007/3-540-45787-9_58)] [**`medi.`**]
- 2D-3D Intensity Based Registration of DSA and MRA - A Comparison of Similarity Measures. [[PUB](https://doi.org/10.1007/3-540-45787-9_63)] [**`medi.`**]
- 3D-Visualization and Registration for Neurovascular Compression Syndrome Analysis. [[PUB](https://doi.org/10.1007/3-540-45786-0_49)] [**`medi.`**]
- A Comparison of 2D-3D Intensity-Based Registration and Feature-Based Registration for Neurointerventions. [[PUB](https://doi.org/10.1007/3-540-45787-9_65)] [**`medi.`**]
- A New Similarity Measure for Nonrigid Volume Registration Using Known Joint Distribution of Target Tissue: Application to Dynamic CT Data of the Liver. [[PUB](https://doi.org/10.1007/3-540-45787-9_62)] [**`medi.`**]
- A Novel Image Similarity Measure for Registration of 3-D MR Images and X-Ray Projection Images. [[PUB](https://doi.org/10.1007/3-540-45787-9_59)] [**`medi.`**]
- A Viscous Fluid Model for Multimodal Non-rigid Image Registration Using Mutual Information. [[PUB](https://doi.org/10.1007/3-540-45787-9_68)] [**`medi.`**]
- Atlas-Based Segmentation and Tracking of 3D Cardiac MR Images Using Non-rigid Registration. [[PUB](https://doi.org/10.1007/3-540-45786-0_79)] [**`medi.`**]
- Brownian Warps: A Least Committed Prior for Non-rigid Registration. [[PUB](https://doi.org/10.1007/3-540-45787-9_70)] [**`medi.`**]
- Co-registration of Histological, Optical and MR Data of the Human Brain. [[PUB](https://doi.org/10.1007/3-540-45786-0_68)] [**`medi.`**]
- Comparison of Cardiac Motion Across Subjects Using Non-rigid Registration. [[PUB](https://doi.org/10.1007/3-540-45786-0_89)] [**`medi.`**]
- Cortical Surface Registration Using Texture Mapped Point Clouds and Mutual Information. [[PUB](https://doi.org/10.1007/3-540-45787-9_67)]
- Incorporating Non-rigid Registration into Expectation Maximization Algorithm to Segment MR Images. [[PUB](https://doi.org/10.1007/3-540-45786-0_70)] [**`medi.`**]
- Integrated Image Registration for Cardiac MR Perfusion Data. [[PUB](https://doi.org/10.1007/3-540-45786-0_81)] [**`medi.`**]
- Inter Subject Registration of Functional and Anatomical Data Using SPM. [[PUB](https://doi.org/10.1007/3-540-45787-9_74)] [**`medi.`**]
- Intra-patient Prone to Supine Colon Registration for Synchronized Virtual Colonoscopy. [[PUB](https://doi.org/10.1007/3-540-45787-9_72)] [**`medi.`**]
- MAP MRF Joint Segmentation and Registration. [[PUB](https://doi.org/10.1007/3-540-45786-0_72)] [**`medi.`**]
- Multi-modal Image Registration by Minimising Kullback-Leibler Distance. [[PUB](https://doi.org/10.1007/3-540-45787-9_66)] [**`medi.`**]
- Myocardial Delineation via Registration in a Polar Coordinate System. [[PUB](https://doi.org/10.1007/3-540-45786-0_80)] [**`medi.`**]
- Non-rigid Registration with Use of Hardware-Based 3D Bézier Functions. [[PUB](https://doi.org/10.1007/3-540-45787-9_69)] [**`medi.`**]
- Nonrigid Registration Using Regularized Matching Weighted by Local Structure. [[PUB](https://doi.org/10.1007/3-540-45787-9_73)] [**`medi.`**]
- Preoperative Analysis of Optimal Imaging Orientation in Fluoroscopy for Voxel-Based 2-D/3-D Registration. [[PUB](https://doi.org/10.1007/3-540-45787-9_61)]
- Projection Profile Matching for Intraoperative MRI Registration Embedded in MR Imaging Sequence. [[PUB](https://doi.org/10.1007/3-540-45787-9_21)] [**`medi.`**]
- Registration of Preoperative CTA and Intraoperative Fluoroscopic images for Assisting Aortic Stent Grafting. [[PUB](https://doi.org/10.1007/3-540-45787-9_60)] [**`medi.`**]
- Robust Registration of Multi-modal Images: Towards Real-Time Clinical Applications. [[PUB](https://doi.org/10.1007/3-540-45787-9_18)] [**`medi.`**]
- Specification Method of Surface Measurement for Surgical Navigation: Ridgeline Based Organ Registration. [[PUB](https://doi.org/10.1007/3-540-45787-9_14)] [**`medi.`**]
- Using Points and Surfaces to Improve Voxel-Based Non-rigid Registration. [[PUB](https://doi.org/10.1007/3-540-45787-9_71)] [**`medi.`**]
- Validation of Volume-Preserving Non-rigid Registration: Application to Contrast-Enhanced MR-Mammography. [[PUB](https://doi.org/10.1007/3-540-45786-0_38)] [**`medi.`**]

### INFOCOM
- Impact of Segments Aggregation on TCP Reno Flows in Optical Burst Switching Networks. [[PUB](https://doi.org/10.1109/INFCOM.2002.1019434)]

## 2001

### CVPR
- 2D-3D Rigid Registration of X-Ray Fluoroscopy and CT Images Using Mutual Information and Sparsely Sampled Histogram Estimators. [[PUB](https://doi.org/10.1109/CVPR.2001.991032)]
- 3D Reconstruction from 360 x 360 Mosaics. [[PUB](https://doi.org/10.1109/CVPR.2001.990927)]
- Dense Image Matching with Global and Local Statistical Criteria: A Variational Approach. [[PUB](https://doi.org/10.1109/CVPR.2001.990458)]
- Eliminating Ghosting and Exposure Artifacts in Image Mosaics. [[PUB](https://doi.org/10.1109/CVPR.2001.991005)]
- Fast Focal Length Solution in Partial Panoramic Image Stitching. [[PUB](https://doi.org/10.1109/CVPR.2001.991031)] [**`oth.`**]
- Geocoded Terrestrial Mosaics Using Pose Sensors and Video Registration. [[PUB](https://doi.org/10.1109/CVPR.2001.990570)]
- Image Registration by Aligning Entropies. [[PUB](https://doi.org/10.1109/CVPR.2001.990979)]
- Local Gradient, Global Matching, Piecewise-Smooth Optical Flow. [[PUB](https://doi.org/10.1109/CVPR.2001.991034)] [**`oth.`**]
- Matching of Double-Sided Document Images to Remove Interference. [[PUB](https://doi.org/10.1109/CVPR.2001.990651)]
- Registration via Direct Methods: A Statistical Approach. [[PUB](https://doi.org/10.1109/CVPR.2001.990637)]

### ICCV
- Accurate Optical Flow in Noisy Image Sequences. [[PUB](https://doi.ieeecomputersociety.org/10.1109/ICCV.2001.10088)] [**`oth.`**]
- Automatic Registration of 2-D with 3-D Imagery in Urban Environments. [[PUB](https://doi.org/10.1109/ICCV.2001.937699)] [**`pc.`**]
- Concentric Mosaic(s)Planar Motion and 1D Cameras. [[PUB](https://doi.org/10.1109/ICCV.2001.937624)] [**`oth.`**]
- Estimation and Interpretation of Discontinuities in Optical Flow Fields. [[PUB](https://doi.ieeecomputersociety.org/10.1109/ICCV.2001.10014)] [**`oth.`**]
- Stochastic Rigidity: Image Registration for Nowhere-Static Scenes. [[PUB](https://doi.ieeecomputersociety.org/10.1109/ICCV.2001.10086)]
- Template Matching Approach to Content Based Image Indexing by Low Dimensional Euclidean Embedding. [[PUB](https://doi.org/10.1109/ICCV.2001.937676)]
- Towards Real-Time Multi-Modality 3-D Medical Image Registration. [[PUB](https://doi.ieeecomputersociety.org/10.1109/ICCV.2001.10068)] [**`medi.`**]

### IJCAI
- Fuzzy Conceptual Graphs for Matching Images of Natural Scenes.

### TPAMI
- Best-Match Retrieval for Structured Images. [[PUB](https://doi.org/10.1109/34.935845)]
- Computing Optical Flow with Physical Models of Brightness Variation. [[PUB](https://doi.org/10.1109/34.927465)] [**`oth.`**]
- Robust Point Correspondence Applied to Two-and Three-Dimensional Image Registration. [[PUB](https://doi.org/10.1109/34.908967)]

### TMI
- 3D Registration and Fusion of Ultrasound and MRI Using Major Vessels as Fiducial Markers. [[PUB](https://doi.org/10.1109/42.921484)]
- A Bound on Mutual Information for Image Registration. [[PUB](https://doi.org/10.1109/42.938252)] [**`medi.`**]
- Automated Detection of Pulmonary Nodules in Helical CT Images Based on an Improved Template-matching Technique. [[PUB](https://doi.org/10.1109/42.932744)] [**`medi.`**]
- Consistent Image Registration. [[PUB](https://doi.org/10.1109/42.932742)] [**`medi.`**]
- Elastic Registration of fMRI Data Using Bezier-Spline Transformations. [[PUB](https://doi.org/10.1109/42.918470)]
- Hierarchical Estimation of a Dense Deformation Field for 3D Robust Registration. [[PUB](https://doi.org/10.1109/42.925292)]
- Landmark-Based Elastic Registration Using Approximating Thin-Plate Splines. [[PUB](https://doi.org/10.1109/42.929618)]
- Multistage Hybrid Active Appearance Model Matching: Segmentation of Left and Right Ventricles in Cardiac MR Images. [[PUB](https://doi.org/10.1109/42.925294)] [**`medi.`**]
- Rigid Registration of 3D Ultrasound with MR Images: A New Approach Combining Intensity and Gradient Information. [[PUB](https://doi.org/10.1109/42.959301)] [**`medi.`**]
- The Distribution of Target Registration Error in Rigid-body, Point-based Registration. [[PUB](https://doi.org/10.1109/42.952729)]

### MIA
- A global optimisation method for robust affine registration of brain images. [[PUB](https://doi.org/10.1016/S1361-8415(01)00036-6)]. [**`medi.`**]
- Segmentation of brain 3D MR images using level sets and dense registration. [[PUB](https://doi.org/10.1016/S1361-8415(01)00039-1)]. [**`medi.`**]
- Talairach-Tournoux brain atlas registration using a metalforming principle-based finite element method. [[PUB](https://doi.org/10.1016/S1361-8415(01)00045-7)]. [**`medi.`**]

### MICCAI
- A Binary Entropy Measure to Assess Nonrigid Registration Algorithms. [[PUB](https://doi.org/10.1007/3-540-45468-3_32)] [**`medi.`**]
- A Generic Framework for Non-rigid Registration Based on Non-uniform Multi-level Free-Form Deformations. [[PUB](https://doi.org/10.1007/3-540-45468-3_69)] [**`medi.`**]
- A Maximum Likelihood Approach for 2-D to 3-D Registration. [[PUB](https://doi.org/10.1007/3-540-45468-3_195)] [**`medi.`**]
- A Methodology to Validate MRI/SPECT Registration Methods Using Realistic Simulated SPECT Data. [[PUB](https://doi.org/10.1007/3-540-45468-3_33)] [**`medi.`**]
- A New Method for the Registration of Cardiac PET and MR Images Using Deformable Model Based Segmentation of the Main Thorax Structures. [[PUB](https://doi.org/10.1007/3-540-45468-3_67)] [**`medi.`**]
- A Novel Nonrigid Registration Algorithm and Applications. [[PUB](https://doi.org/10.1007/3-540-45468-3_110)] [**`medi.`**]
- A Stochastic Iterative Closest Point Algorithm (stochastICP). [[PUB](https://doi.org/10.1007/3-540-45468-3_91)]
- Accuracy Validation of Cone-Beam CT Based Registration. [[PUB](https://doi.org/10.1007/3-540-45468-3_231)] [**`medi.`**]
- Affine Registration with Feature Space Mutual Information. [[PUB](https://doi.org/10.1007/3-540-45468-3_66)] [**`medi.`**]
- Analysis of 3D Deformation Fields for Appearance-Based Segmentation. [[PUB](https://doi.org/10.1007/3-540-45468-3_157)]
- Automated Hippocampal Segmentation by Regional Fluid Registration of Serial MRI: Validation and Application in Alzheimer&apos;s Disease. [[PUB](https://doi.org/10.1007/3-540-45468-3_202)] [**`medi.`**]
- Automatic 3D Registration of Lung Surfaces in Computed Tomography Scans. [[PUB](https://doi.org/10.1007/3-540-45468-3_87)]
- Automatic Construction of 3D Statistical Deformation Models Using Non-rigid Registration. [[PUB](https://doi.org/10.1007/3-540-45468-3_10)] [**`medi.`**]
- Automatic Non-linear MRI-Ultrasound Registration for the Correction of Intra-operative Brain Deformations. [[PUB](https://doi.org/10.1007/3-540-45468-3_109)] [**`medi.`**]
- Cardiac Motion Analysis from Ultrasound Sequences Using Non-rigid Registration. [[PUB](https://doi.org/10.1007/3-540-45468-3_106)] [**`medi.`**]
- Clinical Use of a Mutual Information-Based Automated Image Registration System for Conformal Radiotherapy Treatment Planning. [[PUB](https://doi.org/10.1007/3-540-45468-3_184)] [**`medi.`**]
- Endoscope Calibration and Accuracy Testing for 3D/2D Image Registration. [[PUB](https://doi.org/10.1007/3-540-45468-3_229)] [**`medi.`**]
- Evaluation of Cost Functions for Gray Value Matching of 2D Images in Radiotherapy. [[PUB](https://doi.org/10.1007/3-540-45468-3_226)] [**`medi.`**]
- Fast Non-rigid Multimodal Image Registration Using Local Frequency Maps. [[PUB](https://doi.org/10.1007/3-540-45468-3_230)] [**`medi.`**]
- Full 3D Rigid Body Automatic Motion Correction of MRI Images. [[PUB](https://doi.org/10.1007/3-540-45468-3_215)] [**`medi.`**]
- Fusion of Histological Sections and MR Images: Towards the Construction of an Atlas of the Human Basal Ganglia. [[PUB](https://doi.org/10.1007/3-540-45468-3_89)] [**`medi.`**]
- Geometrical Transformation Approximation for 2D/3D Intensity-Based Registration of Portal Images and CT Scan. [[PUB](https://doi.org/10.1007/3-540-45468-3_64)] [**`medi.`**]
- How to Trade Off between Regularization and Image Similarity in Non-rigid Registration?. [[PUB](https://doi.org/10.1007/3-540-45468-3_196)] [**`medi.`**]
- Independent Registration and Virtual Controlled Reduction of Pelvic Ring Fractures. [[PUB](https://doi.org/10.1007/3-540-45468-3_132)] [**`medi.`**]
- Intensity-Based Non-rigid Registration Using Adaptive Multilevel Free-Form Deformation with an Incompressibility Constraint. [[PUB](https://doi.org/10.1007/3-540-45468-3_14)] [**`medi.`**]
- Mass Preserving Mappings and Image Registration. [[PUB](https://doi.org/10.1007/3-540-45468-3_15)]
- Modally Controlled Free Form Deformation for Non-rigid Registration in Image-Guided Liver Surgery. [[PUB](https://doi.org/10.1007/3-540-45468-3_192)] [**`medi.`**]
- Motion Correction of MRI from Orthogonal k-Space Phase Difference. [[PUB](https://doi.org/10.1007/3-540-45468-3_212)] [**`medi.`**]
- Multisubject Non-rigid Registration of Brain MRI Using Intensity and Geometric Features. [[PUB](https://doi.org/10.1007/3-540-45468-3_88)] [**`medi.`**]
- Non-linear Local Registration of Functional Data. [[PUB](https://doi.org/10.1007/3-540-45468-3_113)] [**`medi.`**]
- Novel Algorithms for Robust Registration of Fiducials in CT and MRI. [[PUB](https://doi.org/10.1007/3-540-45468-3_86)] [**`medi.`**]
- Quantifying Small Changes in Brain Ventricular Volume Using Non-rigid Registration. [[PUB](https://doi.org/10.1007/3-540-45468-3_7)] [**`medi.`**]
- Registration and Visualization of Transcranial Magnetic Stimulation on MR Images. [[PUB](https://doi.org/10.1007/3-540-45468-3_248)] [**`medi.`**]
- Registration of 3D Photographs with Spiral CT Images for Soft Tissue Simulation in Maxillofacial Surgery. [[PUB](https://doi.org/10.1007/3-540-45468-3_118)]
- Registration of Reconstructed Post Mortem Optical Data with MR Scans of the Same Patient. [[PUB](https://doi.org/10.1007/3-540-45468-3_114)] [**`medi.`**]
- Registration of the Spine Using a Physically-Based Image Model for Ultrasound. [[PUB](https://doi.org/10.1007/3-540-45468-3_151)] [**`medi.`**]
- Retrospective Evaluation of Inter-subject Brain Registration. [[PUB](https://doi.org/10.1007/3-540-45468-3_31)] [**`medi.`**]
- Rigid Point-Surface Registration Using an EM Variant of ICP for Computer Guided Oral Implantology. [[PUB](https://doi.org/10.1007/3-540-45468-3_90)] [**`medi.`**]
- Robotic Kidney and Spine Percutaneous Procedures Using a New Laser-Based CT Registration Method. [[PUB](https://doi.org/10.1007/3-540-45468-3_30)] [**`medi.`**]
- The Continuous Tabu Search as an Optimizer for 2D-to-3D Biomedical Image Registration. [[PUB](https://doi.org/10.1007/3-540-45468-3_191)] [**`medi.`**]
- The Effect of Organ Motion and Image Artifacts on Monomodal Volume Registration. [[PUB](https://doi.org/10.1007/3-540-45468-3_194)] [**`medi.`**]
- Two-Step Registration of Subacute to Hyperacute Stroke MRIs. [[PUB](https://doi.org/10.1007/3-540-45468-3_193)] [**`medi.`**]
- Using Optical Flow Fields for Polyp Detection in Virtual Colonoscopy. [[PUB](https://doi.org/10.1007/3-540-45468-3_77)] [**`medi.`**]

### IPMI
- A Unified Feature Registration Method for Brain Mapping. [[PUB](https://doi.org/10.1007/3-540-45729-1_31)] [**`medi.`**]
- Automatic 3D ASM Construction via Atlas-Based Landmarking and Volumetric Elastic Registration. [[PUB](https://doi.org/10.1007/3-540-45729-1_7)] [**`medi.`**]
- Automatic Image Registration for MR and Ultrasound Cardiac Images. [[PUB](https://doi.org/10.1007/3-540-45729-1_13)] [**`medi.`**]
- Automatic Registration of Mammograms Based on Linear Structures. [[PUB](https://doi.org/10.1007/3-540-45729-1_15)] [**`medi.`**]
- Estimating Sparse Deformation Fields Using Multiscale Bayesian Priors and 3-D Ultrasound. [[PUB](https://doi.org/10.1007/3-540-45729-1_14)]
- Landmark and Intensity-Based, Consistent Thin-Plate Spline Image Registration. [[PUB](https://doi.org/10.1007/3-540-45729-1_33)] [**`medi.`**]
- Motion Correction Algorithms of the Brain Mapping Community Create Spurious Functional Activations. [[PUB](https://doi.org/10.1007/3-540-45729-1_27)] [**`medi.`**]
- Robust Multimodal Image Registration Using Local Frequency Representations. [[PUB](https://doi.org/10.1007/3-540-45729-1_17)] [**`medi.`**]
- Using a Linear Diagnostic Function and Non-rigid Registration to Search for Morphological Differences Between Populations: An Example Involving the Male and Female Corpus Callosum. [[PUB](https://doi.org/10.1007/3-540-45729-1_37)] [**`medi.`**]
- Validation of Non-rigid Registration Using Finite Element Methods. [[PUB](https://doi.org/10.1007/3-540-45729-1_34)] [**`medi.`**]

### MM
- Automated basis-view and match-point selection for the ArchVision RPC image-based model. [[PUB](https://doi.org/10.1145/500141.500246)]
- FIRM: fuzzily integrated region matching for content-based image retrieval. [[PUB](https://doi.org/10.1145/500141.500237)]

### AISTATS
- Learning mixtures of smooth, nonuniform deformation models for probabilistic image matching. [[PUB](https://proceedings.mlr.press/r3/jojic01a.html)] [**`oth.`**]

## 2000

### CVPR
- A Feature-Based Technique for Joint, Linear Estimation of High-Order Image-to-Mosaic Transformations: Application to Mosaicing the Curved Human Retina. [[PUB](https://doi.org/10.1109/CVPR.2000.854924)]
- A Generalized Optical Flow Constraint and its Physical Interpretation. [[PUB](https://doi.org/10.1109/CVPR.2000.854890)] [**`oth.`**]
- An Energy-Based Framework for Dense 3D Registration of Volumetric Brain Images. [[PUB](https://doi.org/10.1109/CVPR.2000.854805)]
- Matching Images with Different Resolutions. [[PUB](https://doi.org/10.1109/CVPR.2000.855876)] [**`oth.`**]
- Multi-Modality Model-Based Registration in the Cardiac Domain. [[PUB](https://doi.org/10.1109/CVPR.2000.854960)] [**`medi.`**]
- Multiscale Combination of Physically-Based Registration and Deformation Modeling. [[PUB](https://doi.org/10.1109/CVPR.2000.854870)] [**`pc.`**]
- Two-Stage Robust Optical Flow Estimation. [[PUB](https://doi.org/10.1109/CVPR.2000.854930)] [**`oth.`**]

### ECCV
- Geometric Driven Optical Flow Estimation and Segmentation for 3D Reconstruction. [[PUB](https://doi.org/10.1007/3-540-45053-X_54)]
- Intrinsic Images for Dense Stereo Matching with Occlusions. [[PUB](https://doi.org/10.1007/3-540-45054-8_7)] [**`oth.`**]
- Multimodal Elastic Matching of Brain Images. [[PUB](https://doi.org/10.1007/3-540-45053-X_33)] [**`medi.`**]
- Registration with a Moving Zoom Lens Camera for Augmented Reality Applications. [[PUB](https://doi.org/10.1007/3-540-45053-X_37)]

### TPAMI
- An Orientation Reliability Matrix for the Iterative Closest Point Algorithm. [[PUB](https://doi.org/10.1109/34.879805)] [**`pc.`**]
- Fast, Reliable Head Tracking under Varying Illumination: An Approach Based on Registration of Texture-Mapped 3D Models. [[PUB](https://doi.org/10.1109/34.845375)]

### IJCV
- Extracting Structure from Optical Flow Using the Fast Error Search Technique. [[PUB](https://doi.org/10.1023/A:1008111923880)] [**`oth.`**]
- Image Registration Using Wavelet-Based Motion Model. [[PUB](https://doi.org/10.1023/A:1008101718719)]
- Optical Flow Constraints on Deformable Models with Applications to Face Tracking. [[PUB](https://doi.org/10.1023/A:1008122917811)] [**`oth.`**]
- Reliable Estimation of Dense Optical Flow Fields with Large Displacements. [[PUB](https://doi.org/10.1023/A:1008170101536)] [**`oth.`**]
- Systems and Experiment Paper: Construction of Panoramic Image Mosaics with Global and Local Alignment. [[PUB](https://doi.org/10.1023/A:1008195814169)] [**`oth.`**]

### TMI
- Image Registration by Maximization of Combined Mutual Information and Gradient Information. [[PUB](https://doi.org/10.1109/42.876307)] [**`medi.`**]
- Locating Blood Vessels in Retinal Images by Piece-wise Threshold Probing of a Matched Filter Response. [[PUB](https://doi.org/10.1109/42.845178)] [**`medi.`**]
- Registration of Physical Space to Laparoscopic Image Space for use in Minimally Invasive Hepatic Surgery. [[PUB](https://doi.org/10.1109/42.887616)] [**`medi.`**]
- Semiautomatic 3D Image Registration as Applied to Interventional MRI Liver Cancer Treatment. [[PUB](https://doi.org/10.1109/42.845176)]
- Voxel Similarity Measures for 3D Serial MR Brain Image Registration. [[PUB](https://doi.org/10.1109/42.836369)]

### MIA
- Two-dimensional spatial and temporal displacement and deformation field fitting from cardiac magnetic resonance tagging. [[PUB](https://doi.org/10.1016/S1361-8415(00)00018-9)]. [**`oth.`**]

### MICCAI
- A Flouroscopic X-Ray Registration Process for Three-Dimensional Surgical Navigation. [[PUB](https://doi.org/10.1007/978-3-540-40899-4_56)] [**`medi.`**]
- An Image Registration Approach to Automated Calibration for Freehand 3D Ultrasound. [[PUB](https://doi.org/10.1007/978-3-540-40899-4_47)] [**`medi.`**]
- Block Matching: A General Framework to Improve Robustness of Rigid Registration of Medical Images. [[PUB](https://doi.org/10.1007/978-3-540-40899-4_57)] [**`medi.`**]
- Evaluation of an Automatic System for Simulator/Portal Image Matching. [[PUB](https://doi.org/10.1007/978-3-540-40899-4_45)]
- Fiducial Registration from a Single X-Ray Image: A New Technique for Fluoroscopic Guidance and Radiotherapy. [[PUB](https://doi.org/10.1007/978-3-540-40899-4_51)] [**`medi.`**]
- Generalized Correlation Ratio for Rigid Registration of 3D Ultrasound with MR Images. [[PUB](https://doi.org/10.1007/978-3-540-40899-4_58)] [**`medi.`**]
- Image Registration by Maximization of Combined Mututal Information and Gradient Information. [[PUB](https://doi.org/10.1007/978-3-540-40899-4_46)] [**`medi.`**]
- Intraoperative Segmentation and Nonrigid Registration for Image Guided Therapy. [[PUB](https://doi.org/10.1007/978-3-540-40899-4_18)] [**`medi.`**]
- MyoTrack: A 3D Deformation Field Method to Measure Cardiac Motion from Gated SPECT. [[PUB](https://doi.org/10.1007/978-3-540-40899-4_72)]
- Nonrigid Registration of 3D Scalar, Vector and Tensor Medical Data. [[PUB](https://doi.org/10.1007/978-3-540-40899-4_55)] [**`medi.`**]
- Post-Operative Measurement of Acetabular Cup Position Using X-Ray/CT Registration. [[PUB](https://doi.org/10.1007/978-3-540-40899-4_115)] [**`medi.`**]
- Registration of 3D Intraoperative MR Images of the Brain Using a Finite Element Biomechanical Model. [[PUB](https://doi.org/10.1007/978-3-540-40899-4_3)] [**`medi.`**]
- Robust 3D Deformation Field Estimation by Template Propagation. [[PUB](https://doi.org/10.1007/978-3-540-40899-4_53)]
- Symmetrization of the Non-rigid Registration Problem Using Inversion-Invariant Energies: Application to Multiple Sclerosis. [[PUB](https://doi.org/10.1007/978-3-540-40899-4_48)] [**`medi.`**]
- Tetrahedral Mesh Modeling of Density Data for Anatomical Atlases and Intensity-Based Registration. [[PUB](https://doi.org/10.1007/978-3-540-40899-4_54)] [**`medi.`**]
- Toward a Common Validation Methodology for Segmentation and Registration Algorithms. [[PUB](https://doi.org/10.1007/978-3-540-40899-4_43)] [**`medi.`**]
- Volume and Shape Preservation of Enhancing Lesions when Applying Non-rigid Registration to a Time Series of Contrast Enhancing MR Breast Images. [[PUB](https://doi.org/10.1007/978-3-540-40899-4_33)] [**`medi.`**]

### MM
- IRM: integrated region matching for image retrieval. [[PUB](https://doi.org/10.1145/354384.354452)]
- Model-based varying pose face detection and facial feature registration in video images. [[PUB](https://doi.org/10.1145/354384.354510)]

## 1999

### CVPR
- 3D Deformable Image Matching Using Multiscale Minimization of Global Energy Functions. [[PUB](https://doi.org/10.1109/CVPR.1999.784724)] [**`oth.`**]
- A Volumetric Stereo Matching Method: Application to Image-Based Modeling. [[PUB](https://doi.org/10.1109/CVPR.1999.786913)]
- Elastic Registration of Medical Images Using Radial Basis Functions with Compact Support. [[PUB](https://doi.org/10.1109/CVPR.1999.786970)] [**`medi.`**]
- Explaining Optical Flow Events with Parameterized Spatio-Temporal Models. [[PUB](https://doi.org/10.1109/CVPR.1999.786959)] [**`oth.`**]
- Multiscale Image Registration Using Scale Trace Correlation. [[PUB](https://doi.org/10.1109/CVPR.1999.784630)]
- Optimal Eigenfeature Selection by Optimal Image Registration. [[PUB](https://doi.org/10.1109/CVPR.1999.786942)]
- Robust Hierarchical Algorithm for Constructing a Mosaic from Images of the Curved Human Retina. [[PUB](https://doi.org/10.1109/CVPR.1999.784645)]
- Stereo Panorama with a Single Camera. [[PUB](https://doi.org/10.1109/CVPR.1999.786969)]

### ICCV
- Accuracy Bounds and Optimal Computation of Homography for Image Mosaicing Applications. [[PUB](https://doi.org/10.1109/ICCV.1999.791200)] [**`oth.`**]
- Dynamic Feature Ordering for Efficient Registration. [[PUB](https://doi.org/10.1109/ICCV.1999.790395)] [**`pc.`**]
- Free-Form Surface Registration using Surface Signatures. [[PUB](https://doi.org/10.1109/ICCV.1999.790402)]
- Invariant-based Registration of Surface Patches. [[PUB](https://doi.org/10.1109/ICCV.1999.791234)]
- Multi-Frame Optical Flow Estimation using Subspace Constraints. [[PUB](https://doi.org/10.1109/ICCV.1999.791283)] [**`oth.`**]
- Registration of Multiple Point Sets using the EM Algorithm. [[PUB](https://doi.org/10.1109/ICCV.1999.790294)] [**`pc.`**]

### TPAMI
- Cross-Weighted Moments and Affine Invariants for Image Registration and Matching. [[PUB](https://doi.org/10.1109/34.784312)] [**`oth.`**]
- Face Detection From Color Images Using a Fuzzy Pattern Matching Method. [[PUB](https://doi.org/10.1109/34.771326)]
- Pattern Matching Image Compression: Algorithmic and Empirical Results. [[PUB](https://doi.org/10.1109/34.777372)] [**`data.`**]
- RANSAC-Based DARCES: A New Approach to Fast Automatic Registration of Partially Overlapping Range Images. [[PUB](https://doi.org/10.1109/34.809117)] [**`pc.`**]
- The Translation Sensitivity of Wavelet-Based Registration. [[PUB](https://doi.org/10.1109/34.799911)]
- True Multi-Image Alignment and Its Application to Mosaicing and Lens Distortion Correction. [[PUB](https://doi.org/10.1109/34.754589)] [**`oth.`**]

### IJCV
- Combination of Edge Element and Optical Flow Estimates for 3D-Model-Based Vehicle Tracking in Traffic Image Sequences. [[PUB](https://doi.org/10.1023/A:1008112528134)] [**`oth.`**]
- Image Registration for Digital Subtraction Angiography. [[PUB](https://doi.org/10.1023/A:1008074100927)]
- Non Uniform Multiresolution Method for Optical Flow and Phase Portrait Models: Environmental Applications. [[PUB](https://doi.org/10.1023/A:1008161130332)] [**`oth.`**]
- Robust Optical Flow Computation Based on Least-Median-of-Squares Regression. [[PUB](https://doi.org/10.1023/A:1008046826441)] [**`oth.`**]

### TMI
- A Multi-Modal Registration Algorithm of Eye Fundus Images Using Vessels Detection and Hough Transform. [[PUB](https://doi.org/10.1109/42.774169)]
- Biomedical Modeling of the Human Head for Physically-based, Non-rigid Image Registration. [[PUB](https://doi.org/10.1109/42.811267)] [**`medi.`**]
- Enhancing the Multivariate Signal of [15O] water PET Studies with a New Non-Linear Neuroanatomical Registration Algorithm. [[PUB](https://doi.org/10.1109/42.768840)]
- Non-rigid Registration Using Free-form Deformations: Application to Breast MR Images. [[PUB](https://doi.org/10.1109/42.796284)]
- Nonlinear elastic registration of brain images with tumor pathology using a biomechanical model [MRI]. [[PUB](https://doi.org/10.1109/42.790458)] [**`medi.`**]
- Registration of Stereo and Temporal Images of the Retina. [[PUB](https://doi.org/10.1109/42.774168)] [**`medi.`**]
- Retrospective Intermodality Registration Techniques for Images of the Head: Surface-based Versus Volume-based. [[PUB](https://doi.org/10.1109/42.759119)] [**`medi.`**]
- Retrospective Motion Correction in Digital Subtraction Angiography: A Review. [[PUB](https://doi.org/10.1109/42.750248)]
- Retrospective Motion Correction in Digital Subtraction Angiography: A Review&quot;. [[PUB](https://doi.org/10.1109/42.781020)]
- Segmentation, Registration and Measurement of Shape Variation via Image Object Shape. [[PUB](https://doi.org/10.1109/42.811263)] [**`medi.`**]
- Validation of an Optical Flow Method for Tag Displacement Estimation. [[PUB](https://doi.org/10.1109/42.768845)]

### MIA
- Comparative evaluation of multiresolution optimization strategies for multimodality image registration by maximization of mutual information. [[PUB](https://doi.org/10.1016/S1361-8415(99)80030-9)]
- Evaluation of robot-based registration for subtraction radiography. [[PUB](https://doi.org/10.1016/S1361-8415(99)80023-1)]
- Registration and difference analysis of corresponding mammogram images. [[PUB](https://doi.org/10.1016/S1361-8415(99)80001-2)]
- Rigid point feature registration using mutual information. [[PUB](https://doi.org/10.1016/S1361-8415(99)80034-6)] [**`medi.`**] [**`pc.`**]

### MICCAI
- 3-D Deformable Registration of Medical Images Using a Statistical Atlas. [[PUB](https://doi.org/10.1007/10704282_67)] [**`medi.`**]
- 3D Image Matching Using a Finite Element Based Elastic Deformation Model. [[PUB](https://doi.org/10.1007/10704282_22)]
- A Single Image Registration Method for CT Guided Interventions. [[PUB](https://doi.org/10.1007/10704282_87)] [**`medi.`**]
- A Volumetric Optical Flow Method for Measurement of Brain Deformation from Intraoperative Magnetic Resonance Images. [[PUB](https://doi.org/10.1007/10704282_101)]
- AcouStick: A Tracked A-Mode Ultrasonography System for Registration in Image-Guided Surgery. [[PUB](https://doi.org/10.1007/10704282_104)] [**`medi.`**]
- Automated Registration and Fusion of Functional and Anatomical MRI for Navigated Neurosurgery. [[PUB](https://doi.org/10.1007/10704282_103)] [**`medi.`**]
- Automated Registration of Ultrasound with CT Images: Application to Computer Assisted Prostate Radiotherapy and Orthopedics. [[PUB](https://doi.org/10.1007/10704282_84)] [**`medi.`**]
- Automatic Identification of a Particular Vertebra in the Spinal Column Using Surface-Based Registration. [[PUB](https://doi.org/10.1007/10704282_66)] [**`medi.`**]
- Entropy-Based, Multiple-Portal-to-3DCT Registration for Prostate Radiotherapy Using Iteratively Estimated Segmentation. [[PUB](https://doi.org/10.1007/10704282_61)] [**`medi.`**]
- Exploiting 2-D to 3-D Intra-operative Image Registration for Qualitative Evaluations and Post-operative Simulations. [[PUB](https://doi.org/10.1007/10704282_89)] [**`medi.`**]
- Fully Automatic 3D/2D Subtracted Angiography Registration. [[PUB](https://doi.org/10.1007/10704282_72)] [**`medi.`**]
- Gray-Value Based Registration of CT and MR Images by Maximization of Local Correlation. [[PUB](https://doi.org/10.1007/10704282_71)] [**`medi.`**]
- Medical Image Registration with Robust Multigrid Techniques. [[PUB](https://doi.org/10.1007/10704282_74)] [**`medi.`**]
- Multi-variate Mutual Information for Registration. [[PUB](https://doi.org/10.1007/10704282_65)] [**`medi.`**]
- Non-rigid Registration by Geometry-Constrained Diffusion. [[PUB](https://doi.org/10.1007/10704282_58)] [**`medi.`**]
- Nonrigid 3-D/2-D Registration of Images Using Statistical Models. [[PUB](https://doi.org/10.1007/10704282_15)] [**`medi.`**]
- Probabilistic Brain Atlas Construction: Thin-Plate Spline Warping via Maximization of Mutual Information. [[PUB](https://doi.org/10.1007/10704282_68)] [**`medi.`**]
- Registration of Video Images to Tomographic Images by Optimising Mutual Information Using Texture Mapping. [[PUB](https://doi.org/10.1007/10704282_62)] [**`medi.`**]
- Spotlights: A Robust Method for Surface-Based Registration in Orthopedic Surgery. [[PUB](https://doi.org/10.1007/10704282_102)] [**`medi.`**]
- Surface Registration for Use in Interactive Image-Guided Liver Surgery. [[PUB](https://doi.org/10.1007/10704282_97)]
- Synthetic Image Modalities Generated from Matched CT and MRI Data: A New Approach for Using MRI in Brachytherapy. [[PUB](https://doi.org/10.1007/10704282_105)] [**`medi.`**]
- Towards a Better Comprehension of Similarity Measures Used in Medical Image Registration. [[PUB](https://doi.org/10.1007/10704282_60)] [**`medi.`**]
- Tree Representation and Implicit Tree Matching for a Coarse to Fine Image Matching Algorithm. [[PUB](https://doi.org/10.1007/10704282_70)]
- Understanding the &quot;Demon&apos;s Algorithm&quot;: 3D Non-rigid Registration by Gradient Descent. [[PUB](https://doi.org/10.1007/10704282_64)] [**`medi.`**]

### IPMI
- A Fast Mutual Information Method for Multi-modal Registration. [[PUB](https://doi.org/10.1007/3-540-48714-X_47)] [**`medi.`**]
- Approximating Thin-Plate Splines for Elastic Registration: Integration of Landmark Errors and Orientation Attributes. [[PUB](https://doi.org/10.1007/3-540-48714-X_19)] [**`medi.`**]
- Consistent Linear-Elastic Transformations for Image Matching. [[PUB](https://doi.org/10.1007/3-540-48714-X_17)]
- Hierarchical Matching of Cortical Features for Deformable Brain Image Registration. [[PUB](https://doi.org/10.1007/3-540-48714-X_14)] [**`medi.`**]
- Non-linear Registration with the Variable Viscosity Fluid Algorithm. [[PUB](https://doi.org/10.1007/3-540-48714-X_18)] [**`medi.`**]
- Registration of Cortical Anatomical Structures via Robust 3D Point Matching. [[PUB](https://doi.org/10.1007/3-540-48714-X_13)] [**`medi.`**]

### MM
- Building mosaics from video using MPEG motion vectors. [[PUB](https://doi.org/10.1145/319878.319886)] [**`data.`**]

### AI
- A Non-Rigid Registration Algorithm for Dynamic Breast MR Images. [[PUB](https://doi.org/10.1016/S0004-3702(99)00073-9)]. [**`medi.`**]

## 1998

### CVPR
- A Statistical Framework for Long-Range Feature Matching in Uncalibrated Image Mosaicing. [[PUB](https://doi.org/10.1109/CVPR.1998.698643)]
- Anomaly Detection through Registration. [[PUB](https://doi.org/10.1109/CVPR.1998.698624)] [**`medi.`**]
- Creaseness Measures for CT and MR Image Registration. [[PUB](https://doi.org/10.1109/CVPR.1998.698679)] [**`medi.`**]
- Head Tracking via Robust Registration in Texture Map Images. [[PUB](https://doi.org/10.1109/CVPR.1998.698653)] [**`oth.`**]
- Interactive Construction of 3D Models from Panoramic Mosaics. [[PUB](https://doi.org/10.1109/CVPR.1998.698641)] [**`oth.`**]

### ICCV
- A Fast and Robust Approach for Registration of Partially Overlapping Range Images. [[PUB](https://doi.org/10.1109/ICCV.1998.710725)] [**`pc.`**]
- A Two-Stage Robust Statistical Method for Temporal Registration from Features of Various Type. [[PUB](https://doi.org/10.1109/ICCV.1998.710728)] [**`medi.`**]
- Automatic Registration of 3-D Ultrasound Images. [[PUB](https://doi.org/10.1109/ICCV.1998.710734)] [**`medi.`**]
- Bias-Corrected Optical Flow Estimation for Road Vehicle Tracking. [[PUB](https://doi.org/10.1109/ICCV.1998.710839)] [**`oth.`**]
- Finding the Epipole from Uncalibrated Optical Flow. [[PUB](https://doi.org/10.1109/ICCV.1998.710836)] [**`oth.`**]
- Optical Flow Estimation Using Wavelet Motion Model. [[PUB](https://doi.org/10.1109/ICCV.1998.710837)] [**`oth.`**]
- Utilization of Stereo Disparity and Optical Flow Information for Human Interaction. [[PUB](https://doi.org/10.1109/ICCV.1998.710855)]

### ECCV
- A Solution for the Registration of Multiple 3D Point Sets Using Unit Quaternions. [[PUB](https://doi.org/10.1007/BFb0054732)] [**`pc.`**]
- Decoupling Fourir Components of Dynamic Image Sequences: A Theory of Signal Separation, Image Segmentation, and Optical Flow Estimation. [[PUB](https://doi.org/10.1007/BFb0054734)] [**`oth.`**]
- Finding Surface Correspondance for Object Recognition and Registration Using Pairwise Geometric Histograms. [[PUB](https://doi.org/10.1007/BFb0054772)]
- Optical Flow Using Overlapped Basis Functions for Solving Global Motion Problems. [[PUB](https://doi.org/10.1007/BFb0054748)] [**`oth.`**]
- Robust Registration of Dissimilar Single and Multimodal Images. [[PUB](https://doi.org/10.1007/BFb0054733)]
- Robust Video Mosaicing through Topology Inference and Local to Global Alignment. [[PUB](https://doi.org/10.1007/BFb0054736)]

### TPAMI
- Correction to: &quot;Reducing &apos;Structure From Motion&apos;: A General Framework for Dynamic Vision Part 2: Implementation and Experimental Assessment&quot;. [[PUB](http://doi.ieeecomputersociety.org/10.1109/TPAMI.1998.10001)]
- Registration and Integration of Multiple Object Views for 3D Model Construction. [[PUB](https://doi.org/10.1109/34.655652)] [**`pc.`**]
- Revised Definition of Optical Flow: Integration of Radiometric and Geometric Cues for Dynamic Scene Analysis. [[PUB](https://doi.org/10.1109/34.713362)] [**`oth.`**]
- Unconstrained Automatic Image Matching Using Multiresolutional Critical-Point Filters. [[PUB](https://doi.org/10.1109/34.713364)]

### IJCV
- Continuous Time Matching Constraints for Image Streams. [[PUB](https://doi.org/10.1023/A:1008006815607)]
- Diffeomorphisms Groups and Pattern Matching in Image Analysis. [[PUB](https://doi.org/10.1023/A:1008001603737)]
- Exploiting Discontinuities in Optical Flow. [[PUB](https://doi.org/10.1023/A:1008026031844)] [**`oth.`**]
- Quasi-Invariant Parameterisations and Matching of Curves in Images. [[PUB](https://doi.org/10.1023/A:1008011016516)]
- Reliable and Efficient Computation of Optical Flow. [[PUB](https://doi.org/10.1023/A:1008005509994)] [**`oth.`**]

### TMI
- A Comparison of Similarity Measures for Use in 2D-3D Medical Image Registration. [[PUB](https://doi.org/10.1109/42.730403)] [**`medi.`**]
- Anatomy based registration of CT-scan and intraoperative X-ray images for guiding a surgical robot. [[PUB](https://doi.org/10.1109/42.736023)] [**`medi.`**]
- Predicting error in rigid-body, point-based registration. [[PUB](https://doi.org/10.1109/42.736021)]
- Registration of head CT images to physical space using a weighted combination of points and surfaces. [[PUB](https://doi.org/10.1109/42.736031)]
- Registration of real and CT-derived virtual bronchoscopic images to assist transbronchial biopsy. [[PUB](https://doi.org/10.1109/42.736022)] [**`medi.`**]
- Segmentation and Tracking in Echocardiographic Sequences: Active Contours Guided by Optical Flow Estimates. [[PUB](https://doi.org/10.1109/42.700739)]
- Surface-based registration of CT images to physical space for image-guided surgery of the spine: a sensitivity study. [[PUB](https://doi.org/10.1109/42.736029)] [**`medi.`**]
- Visual Assessment of the Accuracy of Retrospective Registration of MR and CT Images of the Brain. [[PUB](https://doi.org/10.1109/42.730402)] [**`medi.`**]

### MIA
- An efficient motion estimator with application to medical image registration. [[PUB](https://doi.org/10.1016/S1361-8415(01)80029-3)]. [**`medi.`**]
- Image matching as a diffusion process: an analogy with Maxwell&apos;s demons. [[PUB](https://doi.org/10.1016/S1361-8415(98)80022-4)]. [**`oth.`**]
- The detection and significance of subtle changes in mixed-signal brain lesions by serial MRI scan matching and spatial normalization. [[PUB](https://doi.org/10.1016/S1361-8415(98)80021-2)]. [**`medi.`**]

### MICCAI
- 3D/2D Registration via Skeletal Near Projective Invariance in Tubular Objects. [[PUB](https://doi.org/10.1007/BFb0056284)] [**`medi.`**]
- A Biomechanical Model of Soft Tissue Deformation, with Applications to Non-rigid Registration of Brain Images with Tumor Pathology. [[PUB](https://doi.org/10.1007/BFb0056238)] [**`medi.`**]
- A Comparison of Simularity Measures for use in 2D-3D Medical Image Registration. [[PUB](https://doi.org/10.1007/BFb0056305)] [**`medi.`**]
- A Fast Technique for Motion Correction in DSA Using a Feature-Based, Irregular Grid. [[PUB](https://doi.org/10.1007/BFb0056244)] [**`medi.`**]
- A Novel Approach for the Registration of 2D Portal and 3D CT Images for Treatment Setup Verification in Radiotherapy. [[PUB](https://doi.org/10.1007/BFb0056297)] [**`medi.`**]
- Autofocusing of Clinical Shoulder MR Images for Correction of Motion Artifacts. [[PUB](https://doi.org/10.1007/BFb0056245)] [**`medi.`**]
- Elastic Model Based Non-rigid Registration Incorporation Statistical Shape Information. [[PUB](https://doi.org/10.1007/BFb0056306)] [**`medi.`**]
- Feature-Based Registration of Medical Images: Estimation and Validation of the Pose Accuracy. [[PUB](https://doi.org/10.1007/BFb0056300)] [**`medi.`**]
- Image Registration Based on Thin-Plate Splines and Local Estimates of Anisotropic Landmark Localization Uncertainties. [[PUB](https://doi.org/10.1007/BFb0056307)] [**`medi.`**]
- Multi-modal Volume Registration Using Joint Intensity Distributions. [[PUB](https://doi.org/10.1007/BFb0056295)] [**`medi.`**]
- Multimodality Deformable Registration of Pre- and Intraoperative Images for MRI-guided Brain Surgery. [[PUB](https://doi.org/10.1007/BFb0056296)] [**`medi.`**]
- Non-linear Cerebral Registration with Sulcal Constraints. [[PUB](https://doi.org/10.1007/BFb0056286)] [**`medi.`**]
- Non-rigid Multimodal Image Registration Using Mutual Information. [[PUB](https://doi.org/10.1007/BFb0056299)] [**`medi.`**]
- Non-rigid Registration of Breast MR Images Using Mutual Information. [[PUB](https://doi.org/10.1007/BFb0056304)] [**`medi.`**]
- Real-Time Registration of 3D Cerebral Vessels to X-ray Angiograms. [[PUB](https://doi.org/10.1007/BFb0056302)] [**`medi.`**]
- The Correlation Ratio as a New Similarity Measure for Multimodal Image Registration. [[PUB](https://doi.org/10.1007/BFb0056301)] [**`medi.`**]
- Three-Dimensional Joint Kinematics Using Bone Surface Registration: A Computer Assisted Approach with an Application to the Wrist Joint in Vivo. [[PUB](https://doi.org/10.1007/BFb0056256)]

## 1997

### CVPR
- A Hybrid Framework for Surface Registration and Deformable Models. [[PUB](https://doi.org/10.1109/CVPR.1997.609458)] [**`pc.`**]
- Deformable Multi Template Matching with Application to Portal Images. [[PUB](https://doi.org/10.1109/CVPR.1997.609352)]
- Ego-Motion Estimation Using Optical Flow Fields Observed from Multiple Cameras. [[PUB](https://doi.org/10.1109/CVPR.1997.609365)] [**`oth.`**]
- Fast 3D Stabilization and Mosaic Construction. [[PUB](https://doi.org/10.1109/CVPR.1997.609396)] [**`oth.`**]
- Projective registration with difference decomposition. [[PUB](https://doi.org/10.1109/CVPR.1997.609345)] [**`oth.`**]
- Using geometric corners to build a 2D mosaic from a set of image. [[PUB](https://doi.org/10.1109/CVPR.1997.609359)] [**`oth.`**]

### TPAMI
- Optimal Registration of Object Views Using Range Data. [[PUB](https://doi.org/10.1109/34.625115)]
- Rigid Body Segmentation and Shape Description from Dense Optical Flow Under Weak Perspective. [[PUB](https://doi.org/10.1109/34.574794)] [**`oth.`**]
- The Illumination-Invariant Matching of Deterministic Local Structure in Color Images. [[PUB](https://doi.org/10.1109/34.625119)]
- Visual Image Retrieval by Elastic Matching of User Sketches. [[PUB](https://doi.org/10.1109/34.574790)]

### IJCV
- A Framework for Uncertainty and Validation of 3-D Registration Methods Based on Points and Frames. [[PUB](https://doi.org/10.1023/A:1007976002485)]
- A General Motion Model and Spatio-Temporal Filters for Computing Optical Flow. [[PUB](https://doi.org/10.1023/A:1007988028861)] [**`oth.`**]
- Improved Accuracy in Gradient-Based Optical Flow Estimation. [[PUB](https://doi.org/10.1023/A:1007987001439)] [**`oth.`**]
- Matching 3-D Models to 2-D Images. [[PUB](https://doi.org/10.1023/A:1007927623619)]
- Moment and Hypergeometric Filters for High Precision Computation of Focus, Stereo and Optical Flow. [[PUB](https://doi.org/10.1023/A:1007927810205)] [**`oth.`**]
- Spline-Based Image Registration. [[PUB](https://doi.org/10.1023/A:1007996332012)]

### TMI
- A Rapid and Automatic Image Registration Algorithms with Subpixel Accuracy. [[PUB](https://doi.org/10.1109/42.585765)] [**`medi.`**]
- Automatic Correction of Motion Artifacts in Magnetic Resonance Images Using an Entropy Focus Criterion. [[PUB](https://doi.org/10.1109/42.650886)] [**`medi.`**]
- Automatic Registration and Alignment on a Template of Cardiac Stress and Rest Reoriented SPECT Images. [[PUB](https://doi.org/10.1109/42.650870)]
- Motion Correction of PET Images Using Multiple Acquisition Forms. [[PUB](https://doi.org/10.1109/42.563659)] [**`medi.`**]
- Multimodality Image Registration by Maximization of Mutual Information. [[PUB](https://doi.org/10.1109/42.563664)]
- Registration of Head Volume Images Using Implantable Fiducial Markers. [[PUB](https://doi.org/10.1109/42.611354)]
- Three-Dimensional PET Emission Scan Registration and Transmission Scan Synthesis. [[PUB](https://doi.org/10.1109/42.640744)] [**`medi.`**]
- Three-Dimensional Surface Reconstruction Using Optical Flow for Medical Imaging. [[PUB](https://doi.org/10.1109/42.640754)]

### MIA
- A robust point-matching algorithm for autoradiograph alignment. [[PUB](https://doi.org/10.1016/S1361-8415(97)85008-6)] [**`medi.`**] [**`pc.`**]

### IPMI
- A Robust and Efficient Algorithm for Image Registration. [[PUB](https://doi.org/10.1007/3-540-63046-5_44)] [**`medi.`**]
- An Autofocus Algorithm for the Automatic Correction of Motion Artifacts in MR Images. [[PUB](https://doi.org/10.1007/3-540-63046-5_26)] [**`medi.`**]
- Mapping the Cerebral Sulci: Application to Morphological Analysis of the Cortex and to Non-rigid Registration. [[PUB](https://doi.org/10.1007/3-540-63046-5_11)] [**`medi.`**]
- Registration of 3D Medical Images Using Simple Morphological Tools. [[PUB](https://doi.org/10.1007/3-540-63046-5_16)] [**`medi.`**]
- Registration of Abdominal CT and SPECT Images Using Compton Scatter Data. [[PUB](https://doi.org/10.1007/3-540-63046-5_18)] [**`medi.`**]

### MM
- PanoramaExcerpts: Extracting and Packing Panoramas for Video Browsing. [[PUB](https://doi.org/10.1145/266180.266396)]

### KDD
- Image Feature Reduction through Spoiling: Its Application to Multiple Matched Filters for Focus of Attention. [[PUB](http://www.aaai.org/Library/KDD/1997/kdd97-053.php)]

## 1996

### CVPR
- A Space-Sweep Approach to True Multi-Image Matching. [[PUB](https://doi.org/10.1109/CVPR.1996.517097)]
- Skin and Bones: Multi-layer, Locally Affine, Optical Flow and Regularization with Transparency. [[PUB](https://doi.org/10.1109/CVPR.1996.517090)] [**`oth.`**]
- Subpixel Image Registration by Estimating the Polyphase Decomposition of Cross Power Spectrum. [[PUB](https://doi.org/10.1109/CVPR.1996.517123)]
- The Integration of Optical Flow and Deformable Models with Applications to Human Face Shape and Motion Estimation. [[PUB](https://doi.org/10.1109/CVPR.1996.517079)] [**`oth.`**]

### ECCV
- Accuracy vs. Efficiency Trade-offs in Optical Flow Algorithms. [[PUB](https://doi.org/10.1007/3-540-61123-1_137)] [**`oth.`**]
- Generalized Image Matching: Statistical Learning of Physically-Based Deformations. [[PUB](https://doi.org/10.1007/BFb0015569)] [**`oth.`**]
- Image Retrieval Using Scale-Space Matching. [[PUB](https://doi.org/10.1007/BFb0015543)]
- Matching Object Models to Segments from an Optical Flow Field. [[PUB](https://doi.org/10.1007/3-540-61123-1_155)] [**`oth.`**]
- Optical Flow and Phase Portrait Methods for Environmental Satellite Image Sequences. [[PUB](https://doi.org/10.1007/3-540-61123-1_134)]
- Refinement of Optical Flow Estimation and Detection of Motion Edges. [[PUB](https://doi.org/10.1007/3-540-61123-1_135)] [**`oth.`**]

### TPAMI
- A Fast Scalable Algorithm for Discontinuous Optical Flow Estimation. [[PUB](https://doi.org/10.1109/34.481542)] [**`oth.`**]
- Estimating Optical Flow in Segmented Images Using Variable-Order Parametric Models With Local Deformations. [[PUB](https://doi.org/10.1109/34.541407)] [**`oth.`**]
- Evaluation of Ridge Seeking Operators for Multimodality Medical Image Matching. [[PUB](https://doi.org/10.1109/34.491617)]
- Graphical Templates for Model Registration. [[PUB](https://doi.org/10.1109/34.485529)]
- Multiple Constraints to Compute Optical Flow. [[PUB](https://doi.org/10.1109/34.546260)] [**`oth.`**]
- Recognizing Human Facial Expressions From Long Image Sequences Using Optical Flow. [[PUB](https://doi.org/10.1109/34.506414)] [**`oth.`**]
- Subpixel Precision of Straight-Edged Shapes for Registration and Measurement. [[PUB](https://doi.org/10.1109/34.506796)]
- The Performance of Camera Translation Direction Estimators From Optical Flow: Analysis, Comparison, and Theoretical Limits. [[PUB](https://doi.org/10.1109/34.537346)] [**`oth.`**]
- Towards a General Multi-View Registration Technique. [[PUB](https://doi.org/10.1109/34.494643)] [**`pc.`**]

### IJCV
- 3D free-form surface registration and object recognition. [[PUB](https://doi.org/10.1007/BF00127819)] [**`pc.`**]
- New feature points based on geometric invariants for 3D image registration. [[PUB](https://doi.org/10.1007/BF00054999)]
- Rigid, affine and locally affine registration of free-form surfaces. [[PUB](https://doi.org/10.1007/BF00054998)]
- The use of optical flow for the analysis of non-rigid motions. [[PUB](https://doi.org/10.1007/BF00123144)] [**`oth.`**]

### TMI
- Correction of computed tomography motion artifacts using pixel-specific back-projection. [[PUB](https://doi.org/10.1109/42.500142)] [**`medi.`**]
- Image registration based on boundary mapping. [[PUB](https://doi.org/10.1109/42.481446)] [**`medi.`**]
- Registration of 3-D images using weighted geometrical features. [[PUB](https://doi.org/10.1109/42.544501)]
- Tracking myocardial deformation using phase contrast MR velocity fields: a stochastic approach. [[PUB](https://doi.org/10.1109/42.511749)] [**`medi.`**]

### MIA
- Automated 3-D registration of MR and CT images of the head. [[PUB](https://doi.org/10.1016/S1361-8415(96)80011-9)]. [**`medi.`**]
- Comparison of edge-based and ridge-based registration of CT and MR brain images. [[PUB](https://doi.org/10.1016/S1361-8415(96)80010-7)]. [**`medi.`**]

## 1995

### ICCV
- 3D-2D Projective Registration of Free-Form Curves and Surfaces. [[PUB](https://doi.org/10.1109/ICCV.1995.466891)]
- Computation of Coherent Optical Flow by Using Multiple Constraints. [[PUB](https://doi.org/10.1109/ICCV.1995.466776)] [**`oth.`**]
- Hypergeometric Filters for Optical Flow and Affine Matching. [[PUB](https://doi.org/10.1109/ICCV.1995.466860)] [**`oth.`**]
- Matching Constraints and the Joint Image. [[PUB](https://doi.org/10.1109/ICCV.1995.466920)] [**`oth.`**]
- Model-Based 2D&amp;3D Dominant Motion Estimation for Mosaicing and Video Representation. [[PUB](https://doi.org/10.1109/ICCV.1995.466886)]
- Mosaic Based Representations of Video Sequences and Their Applications. [[PUB](https://doi.org/10.1109/ICCV.1995.466883)] [**`oth.`**]
- Optical Flow and Deformable Objects. [[PUB](https://doi.org/10.1109/ICCV.1995.466869)] [**`oth.`**]
- Validation of 3D Registration Methods Based on Points and Frames. [[PUB](https://doi.org/10.1109/ICCV.1995.466890)]

### TPAMI
- A Correlation-Relaxation-Labeling Framework for Computing Optical Flow - Template Matching from a New Perspective. [[PUB](https://doi.org/10.1109/34.406650)]
- Recursive Filters for Optical Flow. [[PUB](https://doi.org/10.1109/34.368151)] [**`oth.`**]

### IJCV
- Optical flow estimation and the interaction between measurement errors at adjacent pixel positions. [[PUB](https://doi.org/10.1007/BF01451744)] [**`oth.`**]
- Optical flow from 1-D correlation: Application to a simple time-to-crash detector. [[PUB](https://doi.org/10.1007/BF01418979)] [**`oth.`**]

### TMI
- An improved method for MRI artifact correction due to translational motion in the imaging plane. [[PUB](https://doi.org/10.1109/42.414612)] [**`medi.`**]
- Automatic registration of CT and MR brain images using correlation of geometrical features. [[PUB](https://doi.org/10.1109/42.387719)] [**`medi.`**]
- Simultaneous usage of homologous points, lines, and planes for optimal, 3-D, linear registration of multimodality imaging data. [[PUB](https://doi.org/10.1109/42.370397)]

### AI
- A Robust Technique for Matching two Uncalibrated Images Through the Recovery of the Unknown Epipolar Geometry. [[PUB](https://doi.org/10.1016/0004-3702(95)00022-4)]. [**`oth.`**]
- Estimation of Optical Flow Based on Higher-Order Spatiotemporal Derivatives in Interlaced and Non-Interlaced Image Sequences. [[PUB](https://doi.org/10.1016/0004-3702(95)00033-X)]. [**`oth.`**]

## 1994

### CVPR
- Adaptive-complexity registration of images. [[PUB](https://doi.org/10.1109/CVPR.1994.323932)]
- An automatic registration method for frameless stereotaxy, image guided surgery, and enhanced reality visualization. [[PUB](https://doi.org/10.1109/CVPR.1994.323862)]
- Extremal points: definition and application to 3D image registration. [[PUB](https://doi.org/10.1109/CVPR.1994.323795)]
- Hierarchical spline-based image registration. [[PUB](https://doi.org/10.1109/CVPR.1994.323829)] [**`oth.`**]
- Locally affine registration of free-form surfaces. [[PUB](https://doi.org/10.1109/CVPR.1994.323872)]
- Motion and structure from one dimensional optical flow. [[PUB](https://doi.org/10.1109/CVPR.1994.323934)] [**`oth.`**]
- Registration of multiple range views for automatic 3-D model building. [[PUB](https://doi.org/10.1109/CVPR.1994.323796)]
- Registration without correspondences. [[PUB](https://doi.org/10.1109/CVPR.1994.323818)]
- Three-dimensional image registration for spiral CT angiography. [[PUB](https://doi.org/10.1109/CVPR.1994.323861)] [**`medi.`**]

### ECCV
- A registration method for rigid objects without point matching. [[PUB](https://doi.org/10.1007/BFb0028344)]
- A Scalar Function Formulation for Optical Flow. [[PUB](https://doi.org/10.1007/3-540-57956-7_13)] [**`oth.`**]
- Association of Motion Verbs with Vehicle Movements Extracted from Dense Optical Flow Fields. [[PUB](https://doi.org/10.1007/BFb0028366)] [**`oth.`**]
- Determination of Optical Flow and its Discontinuities using Non-Linear Diffusion. [[PUB](https://doi.org/10.1007/BFb0028362)] [**`oth.`**]
- Improving Registration of 3-D Medical Images Using a Mechanical Based Method. [[PUB](https://doi.org/10.1007/BFb0028342)] [**`medi.`**]
- Multiple Constraints for Optical Flow. [[PUB](https://doi.org/10.1007/3-540-57956-7_6)] [**`oth.`**]
- Optical Flow Estimation: Advances and Comparisons. [[PUB](https://doi.org/10.1007/3-540-57956-7_5)] [**`oth.`**]
- Registration of a Curve on a Surface Using Differential Properties. [[PUB](https://doi.org/10.1007/BFb0028350)]
- Rigid and Affine Registration of Smooth Surfaces using Differential Properties. [[PUB](https://doi.org/10.1007/BFb0028371)]
- The use of optical flow for the autonomous navigation. [[PUB](https://doi.org/10.1007/3-540-57956-7_16)] [**`oth.`**]

### TPAMI
- Object Identification From Multiple Images Based on Point Matching Under a General Transformation. [[PUB](https://doi.org/10.1109/34.297958)]
- On Poisson Solvers and Semi-Direct Methods for Computing Area Based Optical Flow. [[PUB](https://doi.org/10.1109/34.334395)] [**`oth.`**]
- Part II: 3-D Object Recognition and Shape Estimation from Image Contours Using B-splines, Shape Invariant Matching, and Neural Network. [[PUB](https://doi.org/10.1109/34.273720)] [**`dep.`**]
- Subμm Registration of Fiducial Marks Using Machine Vision. [[PUB](https://doi.org/10.1109/34.308473)]
- Symmetric Phase-Only Matched Filtering of Fourier-Mellin Transforms for Image Registration and Recognition. [[PUB](https://doi.org/10.1109/34.387491)]

### IJCV
- Iterative point matching for registration of free-form curves and surfaces. [[PUB](https://doi.org/10.1007/BF01427149)]

### TMI
- Comments about the coincident bit counting (CBC) criterion for image registration. [[PUB](https://doi.org/10.1109/42.310889)] [**`medi.`**]
- Computer-assisted registration, segmentation, and 3D reconstruction from images of neuronal tissue sections. [[PUB](https://doi.org/10.1109/42.293928)]
- Motion estimation of skeletonized angiographic images using elastic registration. [[PUB](https://doi.org/10.1109/42.310876)] [**`medi.`**]

### MM
- Video Mosaic: Laying Out Time in a Physical Space. [[PUB](https://doi.org/10.1145/192593.192646)] [**`oth.`**]

## 1993

### CVPR
- Mixture models for optical flow computation. [[PUB](https://doi.org/10.1109/CVPR.1993.341161)] [**`oth.`**]
- Obtaining optical flow with multi-orientation filters. [[PUB](https://doi.org/10.1109/CVPR.1993.341149)] [**`oth.`**]
- Using topological information of images to improve stereo matching. [[PUB](https://doi.org/10.1109/CVPR.1993.341043)] [**`oth.`**]

### ICCV
- A framework for the robust estimation of optical flow. [[PUB](https://doi.org/10.1109/ICCV.1993.378214)]
- A generalized brightness change model for computing optical flow. [[PUB](https://doi.org/10.1109/ICCV.1993.378241)] [**`oth.`**]
- Optical flow from 1D correlation: Application to a simple time-to-crash detector. [[PUB](https://doi.org/10.1109/ICCV.1993.378218)] [**`oth.`**]
- Robust computation of optical flow in a multi-scale differential framework. [[PUB](https://doi.org/10.1109/ICCV.1993.378240)] [**`oth.`**]

### TPAMI
- Comments on &quot;Design of Fiducials for Accurate Registration Using Machine Vision&quot;. [[PUB](https://doi.org/10.1109/34.250850)]
- Multimodal Estimation of Discontinuous Optical Flow using Markov Random Fields. [[PUB](https://doi.org/10.1109/34.250841)] [**`oth.`**]
- On Functionals with Greyvalue-Controlled Smoothness Terms for Determining Optical Flow. [[PUB](https://doi.org/10.1109/34.254064)] [**`oth.`**]
- On the Advantages of Polar and Log-Polar Mapping for Direct Estimation of Time-To-Impact from Optical Flow. [[PUB](https://doi.org/10.1109/34.206959)] [**`oth.`**]
- The Accuracy of the Computation of Optical Flow and of the Recovery of Motion Parameters. [[PUB](https://doi.org/10.1109/34.211464)] [**`oth.`**]

### IJCV
- 3-D interpretation of optical flow by renormalization. [[PUB](https://doi.org/10.1007/BF01469345)] [**`oth.`**]
- Image matching using the windowed Fourier phase. [[PUB](https://doi.org/10.1007/BF01469343)] [**`oth.`**]

### TMI
- Coincident bit counting-a new criterion for image registration. [[PUB](https://doi.org/10.1109/42.222663)] [**`medi.`**]
- Matched filter estimation of serial blood vessel diameters from video images. [[PUB](https://doi.org/10.1109/42.232243)] [**`medi.`**]
- Registration and three-dimensional reconstruction of autoradiographic images by the disparity analysis method. [[PUB](https://doi.org/10.1109/42.251130)]
- Registration of 3-D head surfaces using multiple landmarks. [[PUB](https://doi.org/10.1109/42.241879)] [**`medi.`**]

### IPMI
- A Strategy for Automated Multimodality Image Registration Incorporating Anatomical Knowledge and Imager Characteristics. [[PUB](https://doi.org/10.1007/BFb0013788)] [**`medi.`**]
- Image Registration for the Investigation of Atherosclerotic Plaque Movement. [[PUB](https://doi.org/10.1007/BFb0013804)] [**`medi.`**]

### AI
- &quot;Determining optical flow&quot;: A Retrospective. [[PUB](https://doi.org/10.1016/0004-3702(93)90173-9)]. [**`oth.`**]

## 1992

### CVPR
- A MRF approach to optical flow estimation. [[PUB](https://doi.org/10.1109/CVPR.1992.223240)] [**`oth.`**]
- Matching complex images to multiple 3D objects using view description networks. [[PUB](https://doi.org/10.1109/CVPR.1992.223255)]
- Performance of optical flow techniques. [[PUB](https://doi.org/10.1109/CVPR.1992.223269)] [**`oth.`**]

### ECCV
- A Fast Obstacle Detection Method based on Optical Flow. [[PUB](https://doi.org/10.1007/3-540-55426-2_30)] [**`oth.`**]
- Identifying multiple motions from optical flow. [[PUB](https://doi.org/10.1007/3-540-55426-2_29)] [**`oth.`**]
- Matching and Recognition of Road Networks from Aerial Images. [[PUB](https://doi.org/10.1007/3-540-55426-2_99)] [**`rs.`**]

### TPAMI
- A method for registration of 3-D shapes. [[PUB](https://doi.org/10.1109/34.121791)] [**`pc.`**]
- On the Detection of Motion and the Computation of Optical Flow. [[PUB](https://doi.org/10.1109/34.120329)] [**`oth.`**]
- Performance Evaluation of Scene Registration and Stereo Matching for Artographic Feature Extraction. [[PUB](https://doi.org/10.1109/34.121790)]

### IJCV
- Computation of discontinuous optical flow by domain decomposition and shape optimization. [[PUB](https://doi.org/10.1007/BF00127172)] [**`oth.`**]
- Motion recovery from image sequences using only first order optical flow information. [[PUB](https://doi.org/10.1007/BF00133700)] [**`oth.`**]

## 1991

### CVPR
- Probability distributions of optical flow. [[PUB](https://doi.org/10.1109/CVPR.1991.139707)] [**`oth.`**]
- Region based stereo matching oriented image processing. [[PUB](https://doi.org/10.1109/CVPR.1991.139806)] [**`oth.`**]
- Stereopsis and image registration from extended edge features in the absence of camera pose information. [[PUB](https://doi.org/10.1109/CVPR.1991.139664)]

### TPAMI
- Multidimensional Orientation Estimation with Applications to Texture Analysis and Optical Flow. [[PUB](https://doi.org/10.1109/34.85668)] [**`oth.`**]
- On the Mathematical Foundations of Smoothness Constraints for the Determination of Optical Flow and for Surface Reconstruction. [[PUB](https://doi.org/10.1109/34.103272)] [**`oth.`**]
- Registration of Multiple Overlapping Range Images: Scenes Without Distinctive Features. [[PUB](https://doi.org/10.1109/34.93805)] [**`pc.`**]

### IJCV
- Computing optical flow across multiple scales: An adaptive coarse-to-fine strategy. [[PUB](https://doi.org/10.1007/BF00128153)] [**`oth.`**]
- Determining optical flow for irregular domains by minimizing quadratic functionals of a certain class. [[PUB](https://doi.org/10.1007/BF00127124)] [**`oth.`**]

### IPMI
- An Anatomic-Based 3D Registration System of Multimodality and Atlas Data in Neurosurgery. [[PUB](https://doi.org/10.1007/BFb0033750)]
- Interactive 3-D Patient-Image Registration. [[PUB](https://doi.org/10.1007/BFb0033748)] [**`medi.`**]
- Marker Guided Registration of Electromagnetic Dipole Data with Tomographic Images. [[PUB](https://doi.org/10.1007/BFb0033749)] [**`medi.`**]
- Registration of Brain Image by a Multi Resolution Sequential Method. [[PUB](https://doi.org/10.1007/BFb0033751)] [**`medi.`**]

## 1990

### ICCV
- A theory of image matching. [[PUB](https://doi.org/10.1109/ICCV.1990.139520)] [**`oth.`**]
- Computing optical flow from an overconstrained system of linear algebraic equations. [[PUB](https://doi.org/10.1109/ICCV.1990.139485)] [**`oth.`**]
- Matching range images of human faces. [[PUB](https://doi.org/10.1109/ICCV.1990.139627)]
- Multiple light source optical flow. [[PUB](https://doi.org/10.1109/ICCV.1990.139489)] [**`oth.`**]
- Multispectral constraints for optical flow computation. [[PUB](https://doi.org/10.1109/ICCV.1990.139488)]
- Segmentation of optical flow and 3D data for the interpretation of mobile objects. [[PUB](https://doi.org/10.1109/ICCV.1990.139525)] [**`oth.`**]
- Terrain matching by analysis of aerial images. [[PUB](https://doi.org/10.1109/ICCV.1990.139617)] [**`rs.`**]
- Uniqueness, the minimum norm constraint, and analog networks for optical flow along contours. [[PUB](https://doi.org/10.1109/ICCV.1990.139499)] [**`oth.`**]

### ECCV
- Extending the &apos;Oriented Smoothness Constraint&apos; into the Temporal Domain and the Estimation of Derivatives of Optical Flow. [[PUB](https://doi.org/10.1007/BFb0014860)] [**`oth.`**]
- Obstacle Detecion by Evaluation of Optical Flow Fields from Image Sequences. [[PUB](https://doi.org/10.1007/BFb0014859)] [**`oth.`**]
- On the motion of 3D curves and its relationship to optical flow. [[PUB](https://doi.org/10.1007/BFb0014856)] [**`oth.`**]
- Stereo Matching Based on a Combination of Simple Features Used for Matching in Temporal Image Sequences. [[PUB](https://doi.org/10.1007/BFb0014924)] [**`oth.`**]

### TPAMI
- Design of Fiducials for Accurate Registration Using Machine Vision. [[PUB](https://doi.org/10.1109/34.62609)]
- Matching Aerial Images to 3-D Terrain Maps. [[PUB](https://doi.org/10.1109/34.62603)] [**`rs.`**]
- Predicting and Estimating the Accuracy of a Subpixel Registration Algorithm. [[PUB](https://doi.org/10.1109/34.57665)]

### SIGIR
- Machine Learning and Vectorial Matching for an Image Retrieval Model: EXPRIM and the System RIVAGE. [[PUB](https://doi.org/10.1145/96749.98011)]

## 1989

### CVPR
- Region-based optical flow estimation. [[PUB](https://doi.org/10.1109/CVPR.1989.37840)] [**`oth.`**]

### TPAMI
- Camera Geometries for Image Matching in 3-D Machine Vision. [[PUB](https://doi.org/10.1109/34.35494)] [**`oth.`**]
- Efficient Parallel Algorithms for Image Template Matching on Hypercube SIMD Machines. [[PUB](https://doi.org/10.1109/34.24802)]
- Motion Field and Optical Flow: Qualitative Properties. [[PUB](https://doi.org/10.1109/34.24781)] [**`oth.`**]
- Optical Flow with an Intensity-Weighted Smoothing. [[PUB](https://doi.org/10.1109/34.24783)]

## 1988

### CVPR
- From depth and optical flow to rigid body motion. [[PUB](https://doi.org/10.1109/CVPR.1988.196265)] [**`oth.`**]

### ICCV
- Computational Aspects Of Determining Optical Flow. [[PUB](https://doi.org/10.1109/CCV.1988.590041)] [**`oth.`**]
- Matching Perspective Images Using Geometric Constraints And Perceptual Grouping. [[PUB](https://doi.org/10.1109/CCV.1988.590050)]
- Optimal Morphological Approaches To Image Matching And Object Detection. [[PUB](https://doi.org/10.1109/CCV.1988.590053)] [**`oth.`**]
- Parallel Optical Flow Using Local Voting. [[PUB](https://doi.org/10.1109/CCV.1988.590023)]
- Robust Depth Estimation From Optical Flow. [[PUB](https://doi.org/10.1109/CCV.1988.590045)] [**`oth.`**]
- Temporal Edges: The Detection Of Motion And The Computation Of Optical Flow. [[PUB](https://doi.org/10.1109/CCV.1988.590014)] [**`oth.`**]
- Translating Optical Flow Into Token Matches And Depth From Looming. [[PUB](https://doi.org/10.1109/CCV.1988.590021)] [**`oth.`**]

### TPAMI
- On Smoothness of a Vector Field-Application to Optical Flow. [[PUB](https://doi.org/10.1109/34.9116)] [**`oth.`**]
- Transformation of Optical Flow by Camera Rotation. [[PUB](https://doi.org/10.1109/34.3879)] [**`oth.`**]

### IJCV
- Optical flow using spatiotemporal filters. [[PUB](https://doi.org/10.1007/BF00133568)] [**`oth.`**]

## 1987

### IJCAI
- Feature Selection in Colour Images for Token Matching. [[PUB](http://ijcai.org/Proceedings/87-2/Papers/033.pdf)]
- Significant Feature Detection and Matching in Image Pairs. [[PUB](http://ijcai.org/Proceedings/87-2/Papers/055.pdf)]

### TPAMI
- Least-squares fitting of two 3-D point sets. [[PUB](https://www.researchgate.net/publication/224378053_Least-squares_fitting_of_two_3-D_point_sets_IEEE_T_Pattern_Anal)]
- Optical Flow Estimation: An Error Analysis of Gradient-Based Methods with Local Optimization. [[PUB](https://doi.org/10.1109/TPAMI.1987.4767897)] [**`oth.`**]
- Parallel Algorithms for Image Template Matching on Hypercube SIMD Computers. [[PUB](https://doi.org/10.1109/TPAMI.1987.4767990)]
- Registration of Translated and Rotated Images Using Finite Fourier Transforms. [[PUB](https://doi.org/10.1109/TPAMI.1987.4767966)]

### IJCV
- Efficient registration of stereo images by matching graph descriptions of edge segments. [[PUB](https://doi.org/10.1007/BF00123161)]

### AI
- On the Estimation of Optical Flow: Relations between Different Approaches and Some New Results. [[PUB](https://doi.org/10.1016/0004-3702(87)90041-5)]. [**`oth.`**]

### Tutorials
- **[ImageRegistration](https://github.com/quqixun/ImageRegistration)**. :fire:
- [**Medical Image Registration**](https://github.com/natandrade/Tutorial-Medical-Image-Registration). :fire:
- [MICCAI2019] [**learn2reg**](https://github.com/learn2reg/tutorials2019) [PDF](https://github.com/learn2reg/tutorials2019/blob/master/slides). :fire:
- [Sibgrapi 2018] **Practical Review on Medical Image Registration: from Rigid to Deep Learning based Approaches** [[PDF&Slides\]](https://github.com/natandrade/Tutorial-Medical-Image-Registration). :fire:

## 1986

### AAAI
- 3-D Motion Recovery From Time-Varying Optical Flows. [[PUB](http://www.aaai.org/Library/AAAI/1986/aaai86-113.php)] [**`oth.`**]

### TPAMI
- An Image Understanding System Using Attributed Symbolic Representation and Inexact Graph-Matching. [[PUB](https://doi.org/10.1109/TPAMI.1986.4767835)]
- Digital Image Registration Using Projections. [[PUB](https://doi.org/10.1109/TPAMI.1986.4767775)] [**`medi.`**]

## 1985

### TPAMI
- Contour Map Registration Using Fourier Descriptors of Gradient Codes. [[PUB](https://doi.org/10.1109/TPAMI.1985.4767662)]
- Determining Three-Dimensional Motion and Structure from Optical Flow Generated by Several Moving Objects. [[PUB](https://doi.org/10.1109/TPAMI.1985.4767678)] [**`oth.`**]
- Dynamic Occlusion Analysis in Optical Flow Fields. [[PUB](https://doi.org/10.1109/TPAMI.1985.4767677)] [**`oth.`**]
- Template Matching in Rotated Images. [[PUB](https://doi.org/10.1109/TPAMI.1985.4767663)]

### TC
- Correlation of Adjacent Pixels for Multiple Image Registration. [[PUB](https://doi.org/10.1109/TC.1985.1676607)]

## 1984

### AAAI
- Efficient Multiresolution Algorithms for Computing Lightness, Shape-From-Shading, and Optical Flow. [[PUB](http://www.aaai.org/Library/AAAI/1984/aaai84-064.php)] [**`oth.`**]

### TPAMI
- Matching Images Using Linear Features. [[PUB](https://doi.org/10.1109/TPAMI.1984.4767592)] [**`rs.`**]

## 1983

### IJCAI
- The 3D MOSAIC Scene Understanding System. [**`nat.`**] [**`oth.`**]

### TPAMI
- Bounds on (Deterministic) Correlation Functions with Application to Registration. [[PUB](https://doi.org/10.1109/TPAMI.1983.4767373)]
- Multiframe Image Point Matching and 3-D Surface Reconstruction. [[PUB](https://doi.org/10.1109/TPAMI.1983.4767368)]

## 1982

### AAAI
- A Corner Finding Algorithm for Image Analysis and Registration. [[PUB](http://www.aaai.org/Library/AAAI/1982/aaai82-011.php)]
- Edge Detection in Optical Flow Fields. [[PUB](http://www.aaai.org/Library/AAAI/1982/aaai82-007.php)] [**`oth.`**]

### TPAMI
- Computational Cost of Image Registration with a Parallel Binary Array Processor. [[PUB](https://doi.org/10.1109/TPAMI.1982.4767280)]
- Matching Images to Models for Registration and Object Detection via Clustering. [[PUB](https://doi.org/10.1109/TPAMI.1982.4767240)] [**`rs.`**]
- Moving Target Tracking Using Symbolic Registration. [[PUB](https://doi.org/10.1109/TPAMI.1982.4767296)]

## 1981

### IJCAI
- An Iterative Image Registration Technique with an Application to Stereo Vision.

### AI
- Determining Optical Flow. [[PUB](https://doi.org/10.1016/0004-3702(81)90024-2)]. [**`oth.`**]

## 1980

### TPAMI
- The Selection of Critical Subsets for Signal, Image, and Scene Matching. [[PUB](https://doi.org/10.1109/TPAMI.1980.4767030)] [**`rs.`**]

## 1979

### IJCAI
- Motion and Structure from Optical Flow. [**`oth.`**]

### TPAMI
- Matching Segments of Images. [[PUB](https://doi.org/10.1109/TPAMI.1979.4766884)]

## 1977

### IJCAI
- Parametric Correspondence and Chamfer Matching: Two New Techniques for Image Matching. [[PUB](http://ijcai.org/Proceedings/77-2/Papers/024.pdf)] [**`oth.`**]

## 1975

### TC
- Digital Image Registration Method Using Boundary Maps. [[PUB](https://doi.org/10.1109/T-C.1975.224341)]

## 1972

### TC
- A Class of Algorithms for Fast Digital Image Registration. [[PUB](https://doi.org/10.1109/TC.1972.5008923)] [**`rs.`**]

# Learning Resources

Many thanks to [**yzhao062**](https://github.com/yzhao062/anomaly-detection-resources/commits?author=yzhao062) [Anomaly Detection Learning Resources](https://github.com/yzhao062/anomaly-detection-resources). I followed his style to collect resources 

**This resources collect:**

- **Books & Academic Papers** 
- **Datasets**
- **Open-source and Commercial Libraries/Toolkits**
- **On-line Courses and Videos**
- **Key Conferences & Journals**

---

## Papers

### Overview & Survey Papers

#### Medical Image

1. A. Sotiras, et.al., [“Deformable medical image registration: A survey,”]( https://ieeexplore.ieee.org/document/6522524 ) 2013.

2. N. J. Tustison, et.al., [“Learning image-based spatial transformations via convolutional neural networks : A review,” ]( https://www.sciencedirect.com/science/article/abs/pii/S0730725X19300037 )2019.
3. G. Haskins,et.al. [“Deep Learning in Medical Image Registration: A Survey,” ]( https://arxiv.org/pdf/1903.02026.pdf )2019.

4. N. Tustison, et.al., [“Learning image-based spatial transformations via convolutional neural networks: A review,”]( https://www.sciencedirect.com/science/article/abs/pii/S0730725X19300037 )2019.

#### Others

- [Eurographics 2022] [A Survey of Non-Rigid 3D Registration](https://arxiv.org/pdf/2203.07858.pdf) 
- [arXiv 2021] [A comprehensive survey on point cloud registration](https://arxiv.org/pdf/2103.02690.pdf) 




### Key Algorithms

---

## Datasets & Competitions

### Datasets

#### Medical Image 

|                           Dataset                            | Number | Modality  |     Region     |     Format      |
| :----------------------------------------------------------: | :----: | :-------: | :------------: | :-------------: |
|             [DIRLAB](https://med.emory.edu/departments/radiation-oncology/research-laboratories/deformable-image-registration/)              |   10   |  4D  CT   |      Lung      |      .img       |
|                          [LPBA40]()                          |   40   |  3D  MRI  |    T1 Brain    | .img+.hdr  .nii |
|        [IBSR18](https://www.nitrc.org/projects/ibsr/)        |   18   |  3D  MRI  |    T1 Brain    |    .img+.hdr    |
|             [EMPIRE](https://empire10.grand-challenge.org/)             |   30   |   4D CT   |      Lung      |    .mhd+.raw    |
|                          [LiTS]( )                           |  131   |   3D CT   |     Liver      |      .nii       |
| [CT-scans-before-and-after](https://www.kaggle.com/kmader/ct-scans-before-and-after) |        |           |                |                 |
|            [Openi](https://openi.nlm.nih.gov/faq)            |        |   X-ray   |                |                 |
| [POPI](https://www.creatis.insa-lyon.fr/rio/popi-model?action=show&redirect=popi) |   6    |   4D CT   |                |                 |
|            [NLST](https://cdas.cancer.gov/nlst/)             |        |    CT     |      Lung      |                 |
|  [ADNI](http://adni.loni.usc.edu/data-samples/access-data/)  |        |  3D MRI   |     Brain      |                 |
|            [OASIS](http://www.oasis-brains.org/)             |        |  3D MRI   |     Brain      |                 |
| [ABIDE](http://preprocessed-connectomes-project.org/abide/)  |        |  3D MRI   |     Brain      |                 |
| [ADHD200](http://neurobureau.projects.nitrc.org/ADHD200/Introduction.html) |        |           |                |                 |
|    [CUMC12](https://www.synapse.org/#!Synapse:syn3207203)    |   12   |  3D MRI   |     Brain      |    .img+.hdr    |
|    [MGH10](https://www.synapse.org/#!Synapse:syn3207203)     |   10   |  3D MRI   |     Brain      |    .img+.hdr    |
|         [FIRE](https://www.ics.forth.gr/cvrl/fire/)          |  134   | 2D fundus |     Retina     |      .jpg       |
| [MSD](https://drive.google.com/open?id=17IiuM74HPj1fsWwkAfq-5Rc6r5vpxUJF) |        |    CT     |     Liver      |                 |
| [BFH](https://drive.google.com/open?id=17IiuM74HPj1fsWwkAfq-5Rc6r5vpxUJF) |   92   |    CT     |     Liver      |                 |
| [SLIVER](https://drive.google.com/open?id=1xQMmYk9S8En2k_uavytuHeeSmN253jKo) |   20   |    CT     |     Liver      |                 |
| [LSPIG](https://drive.google.com/open?id=1xQMmYk9S8En2k_uavytuHeeSmN253jKo) |   17   |    CT     |     Liver      |                 |
|         [OAI](http://oai.epi-ucsf.org/datarelease/)          | 20000+ |  3D MRI   | Osteoarthritis |                 |
|         [CIMA](https://www.kaggle.com/datasets/jirkaborovec/histology-cima-dataset)          | 108 |  2D   | lesions |     .png        |



#### Natural image

[**Indoor LiDAR-RGBD Scan Dataset**](http://redwood-data.org/indoor_lidar_rgbd/index.html)

[**ETH3D SLAM & Stereo Benchmarks**](https://www.eth3d.net/)

[**EuRoC MAV Dataset**](https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets)

[**ViViD : Vision for Visibility Dataset**](https://sites.google.com/view/dgbicra2019-vivid)

[**Apolloscape: Scene Parsing**]( http://apolloscape.auto/scene.html)

[**KITTI Visual Odometry dataset**](http://www.cvlibs.net/datasets/kitti/eval_odometry.php)

[**NCLT Dataset**](http://robots.engin.umich.edu/nclt/)

[**Oxford Robotcar Dataset**](https://robotcar-dataset.robots.ox.ac.uk/)



#### Remote Sensing 

[**ISPRS Benchmarks**](https://www.isprs.org/education/benchmarks.aspx)

[**HPatches**](https://github.com/hpatches/hpatches-dataset): The HPatches dataset was used as the basis for the local descriptor evaluation challenge that was presented in the Local Features: State of the Art, Open Problems and Performance Evaluation workshop during ECCV 2016.

[**The Zurich Urban Micro Aerial Vehicle Dataset**](http://rpg.ifi.uzh.ch/zurichmavdataset.html)

[**Zurich Summer Dataset**](https://sites.google.com/site/michelevolpiresearch/data/zurich-dataset)

[**Inria Aerial Image Labeling DataSet**](https://project.inria.fr/aerialimagelabeling/)

[**LANDSAT**](https://github.com/olivierhagolle/LANDSAT-Download)

[**NWPU-RESISC45**](https://figshare.com/articles/dataset/NWPU-RESISC45_Dataset_with_12_classes/16674166)

[**DOTA**](https://captain-whu.github.io/DOTA/dataset.html)

[**MUUFLGulfport**](https://github.com/GatorSense/MUUFLGulfport)



#### Point Cloud

**The Stanford 3D Scanning Repository**（斯坦福大学的3d扫描存储库）

http://graphics.stanford.edu/data/3Dscanrep/

这应该是做点云数据最初大家用最多的数据集，其中包含最开始做配准的Bunny、Happy Buddha、Dragon等模型。

[[Stanford 3D](https://graphics.stanford.edu/data/3Dscanrep/)] The Stanford 3D Scanning Repository. [**`pc.`**]



**Shapenet**

ShapeNet是一个丰富标注的大规模点云数据集，其中包含了55中常见的物品类别和513000个三维模型。

The KITTI Vision Benchmark Suite

链接：http://www.cvlibs.net/datasets/kitti/

这个数据集来自德国卡尔斯鲁厄理工学院的一个项目，其中包含了利用KIT的无人车平台采集的大量城市环境的点云数据集（KITTI），这个数据集不仅有雷达、图像、GPS、INS的数据，而且有经过人工标记的分割跟踪结果，可以用来客观的评价大范围三维建模和精细分类的效果和性能。



**Robotic 3D Scan Repository**

链接：http://kos.informatik.uni-osnabrueck.de/3Dscans/

这个数据集比较适合做SLAM研究，包含了大量的 Riegl 和 Velodyne 雷达数据



**佐治亚理工大型几何模型数据集**

链接：https://www.cc.gatech.edu/projects/large_models/



**PASCAL3D+**

链接：http://cvgl.stanford.edu/projects/pascal3d.html

包含了12中刚体分类，每一类超过了3000个实例。并且包含了对应的imageNet中每一类的图像。

**其他总结**

链接：https://github.com/timzhang642/3D-Machine-Learning

 

Other 

**[awesome-point-cloud-analysis](https://github.com/Yochengliu/awesome-point-cloud-analysis#---datasets)**

[[UWA Dataset](https://drive.google.com/drive/folders/1_ZeEIBug_Wd5OyWHlxQZACYCOh1dbB12)]  [**`pc.`**] (Uploaded by @sukun1045 for their repository [shlizee/Predict-Cluster](https://github.com/shlizee/Predict-Cluster))

[[ASL Datasets Repository(ETH)](https://projects.asl.ethz.ch/datasets/doku.php?id=home)] This site is dedicated to provide datasets for the Robotics community  with the aim to facilitate result evaluations and comparisons. [ **`pc.`** ]

[[3D Match](http://3dmatch.cs.princeton.edu/)] Keypoint Matching Benchmark, Geometric Registration Benchmark, RGB-D Reconstruction Datasets. [**`pc.`** ]



### Competitions

#### CVPR

##### 2024

[Image Matching Challenge 2024](https://www.kaggle.com/competitions/image-matching-challenge-2024/overview)

##### 2023

[Image Matching Challenge 2023](https://www.kaggle.com/competitions/image-matching-challenge-2023/overview)

##### 2022

[Image Matching Challenge 2022](https://www.kaggle.com/competitions/image-matching-challenge-2022/overview)

##### 2021

[Image Matching Challenge 2021](https://www.cs.ubc.ca/research/image-matching-challenge/current/)

##### 2020

[The Visual Localization Benchmark](https://www.visuallocalization.net/)



#### [All Challenges](https://grand-challenge.org/challenges/)

##### 2024

[Learn2Reg](https://learn2reg.grand-challenge.org/)

##### 2023

[Learn2reg](https://learn2reg.grand-challenge.org/learn2reg-2023/)

##### 2022

[ACROBAT](https://acrobat.grand-challenge.org/)

> MICCAI 2022

> the AutomatiC Registration Of Breast cAncer Tissue (ACROBAT) challenge

##### 2021

[Learn2Reg](https://learn2reg.grand-challenge.org/Learn2Reg2021/)

##### 2020

[Learn2Reg](https://learn2reg.grand-challenge.org/Learn2Reg2020/)

##### 2019 

[CuRIOUS:2019](https://curious2019.grand-challenge.org/) | [Official solution](https://arxiv.org/ftp/arxiv/papers/1904/1904.10535.pdf)

> 1 Register pre-operative MRI to iUS before tumor resection  
> 2 Register iUS after tumor resection to iUS before tumor resection  

[ANHIR:2019](https://anhir.grand-challenge.org/) | [Official solution](https://www.researchgate.net/publication/332428245_Automatic_Non-rigid_Histological_Image_Registration_challenge)

> IEEE International Symposium on Biomedical Imaging (ISBI) 2019  
> High-resolution (up to 40x magnification) whole-slide images of tissues (lesions, lung-lobes, mammary-glands) were acquired - the original size of our images is up to 100k x 200k pixels. The acquired images are organized in sets of consecutive sections where each slice was stained with a different dye and any two images within a set can be meaningfully registered.

##### 2018 

[iChallenges ](https://ichallenges.grand-challenge.org/) 

[Continuous Registration Challenge](https://continuousregistration.grand-challenge.org/) 

[Multi-shell Diffusion MRI Harmonisation Challenge 2018 (MUSHAC)](https://projects.iq.harvard.edu/cdmri2018/challenge)

##### 2010 

[EMPIRE](https://empire10.grand-challenge.org/)



---

## Toolbox

### Natural image

[C++]  [Python] [OpenCV](https://opencv.org/): OpenCV (Open Source Computer Vision Library) is an open source computer vision and machine learning software library. OpenCV was built to  provide a common infrastructure for computer vision applications and to  accelerate the use of machine perception in the commercial products.

[C++] [PCL: Point Cloud Library](http://pointclouds.org/). The Point Cloud Library (PCL) is a standalone, large scale, open project for 2D/3D image and point cloud processing.

[C++] [Ceres Solver](http://ceres-solver.org/index.html): Ceres Solver is an open source C++ library for modeling and solving  large, complicated optimization problems. It can be used to solve  Non-linear Least Squares problems with bounds constraints and general  unconstrained optimization problems.

[C++] [Open3D](http://www.open3d.org/): Open3D is an open-source library that supports rapid development of  software that deals with 3D data. The Open3D frontend exposes a set of  carefully selected data structures and algorithms in both C++ and  Python. The backend is highly optimized and is set up for  parallelization.

### Medical Image

[c++] [**ITK**](https://itk.org/): Segmentation & Registration Toolkit

An open-source, cross-platform system  that provides developers  with an extensive suite of software tools for image  analysis.  Developed through extreme  programming methodologies. ITK employs  leading-edge algorithms for registering  and segmenting multidimensional data.  

[c++] [Python] [Java] [**SimpleITK**](http://www.simpleitk.org/): a simplified layer built on top of ITK.

[c++] [**ANTs**](http://stnava.github.io/ANTs/): Advanced Normalization Tools.  

Image registration with variable transformations (elastic,  diffeomorphic, diffeomorphisms, unbiased) and similarity metrics  (landmarks, cross-correlation, mutual information, etc.). Image  segmentation with priors & nonparametric, multivariate models.   

[c++] [**Elastix**](https://elastix.lumc.nl/):  open source software, based on the well-known [ITK](http://www.itk.org) . 

The software consists of a collection of algorithms that are commonly used to solve (medical) image registration problems.  [**[manual]**](https://elastix.lumc.nl/download/elastix-5.1.0-manual.pdf)

[C++] [Python] [Java] [R] [Ruby] [Lua] [Tcl] [C#] [**SimpleElastix**](http://simpleelastix.github.io/): a medical image registration library that makes  state-of-the-art image registration really easy to do in languages like  Python, Java and R. 

[**3D slicer**](https://www.slicer.org/) :  an open source software platform for  medical image informatics, image processing, and three-dimensional  visualization. Built over two decades through support from the  National Institutes of Health and a worldwide developer community, Slicer brings free, powerful cross-platform processing tools to  physicians, researchers, and the general public.  



**Github repository for deep learning medical image registration**:

 [Keras] [**VoxelMorph**](https://github.com/voxelmorph/voxelmorph) :fire:

 [Keras] [**FAIM**]( https://github.com/dykuang/Medical-image-registration ) :fire:

 [Tensorflow] [**Weakly-supervised CNN**](https://github.com/YipengHu/label-reg) :fire:

 [Tensorflow] [**RegNet3D** ](https://github.com/hsokooti/RegNet) :fire:

 [Tensorflow] [**Recursive-Cascaded-Networks**](https://github.com/microsoft/Recursive-Cascaded-Networks) 

 [Pytorch] [**Probabilistic Dense Displacement Network**](https://github.com/multimodallearning/pdd_net)

 [Pytorch] [**Linear and Deformable Image Registration**](https://github.com/shreshth211/image-registration-cnn)

 [Pytorch] [**Inverse-Consistent Deep Networks**](https://github.com/zhangjun001/ICNet) 

 [Pytorch] [**Non-parametric image registration**](https://github.com/uncbiag/registration) :fire:

 [Pytorch] [**One Shot Deformable Medical Image Registration**](https://github.com/ToFec/OneShotImageRegistration)

 [Pytorch] [**Image-and-Spatial Transformer Networks**](https://github.com/biomedia-mira/istn)



### Remote Sensing

[C++] [OTB](https://github.com/orfeotoolbox/OTB): Orfeo ToolBox (OTB) is an open-source project for state-of-the-art remote sensing. Built on the shoulders of the open-source geospatial community, it can process high resolution optical, multispectral and radar images at the terabyte scale. A wide variety of applications are available: from ortho-rectification or pansharpening, all the way to classification, SAR processing, and much more!

[C++] [Python] [OpenCV](https://github.com/opencv/opencv): OpenCV (Open Source Computer Vision Library) is an open source computer vision and machine learning software library. OpenCV was built to  provide a common infrastructure for computer vision applications and to  accelerate the use of machine perception in the commercial products.Being a BSD-licensed product, OpenCV makes it easy for businesses to utilize and modify the code.

[C++] [ITK](https://itk.org/):   **Insight Toolkit (ITK)**  an open-source, cross-platform system  that provides developers  with an extensive suite of software tools for image  analysis.  Developed through extreme  programming methodologies, ITK employs  leading-edge algorithms for registering  and segmenting multidimensional data.

[Python] [Spectral Python (SPy)](https://github.com/spectralpython/spectral): Spectral Python (SPy) is a pure Python module for processing hyperspectral image data (imaging spectroscopy data). It has functions for reading, displaying, manipulating, and classifying hyperspectral imagery. 

**Post Processing Tools**

[C++] [enblend](https://sourceforge.net/projects/enblend/): Enblend blends away the seams in a panoramic image mosaic using a multi-resolution spline. Enfuse merges different exposures of the same scene to produce an image that looks much like a tone-mapped image.

[C++] [maxflow](https://pub.ist.ac.at/~vnk/software.html): An implementation of the maxflow algorithm which can be used to detect the optimal seamline.

[C++] [Matlab] [gco-v3.0](https://github.com/nsubtil/gco-v3.0): Multi-label optimization library by Olga Veksler and Andrew Delong.

**Source Code**

[APAP](https://cs.adelaide.edu.au/~tjchin/apap/)

[AANAP](https://github.com/YaqiLYU/AANAP)

[NISwGSP](https://github.com/firdauslubis88/NISwGSP)

[SPHP](https://www.cmlab.csie.ntu.edu.tw/~frank/SPH/cvpr14_SPHP_code.tar)

[Parallax-tolerant image stitching](https://github.com/gain2217/Robust_Elastic_Warping) :fire:



### Point Cloud

#### MeshLab

> 简介：是一款开源、可移植和可扩展的三维几何处理系统。主要用于处理和编辑3D三角网格，它提供了一组用于编辑、清理、修复、检查、渲染、纹理化和转换网格的工具。提供了处理由3D数字化工具/设备生成的原始数据以及3D打印功能，功能全面而且丰富。MeshLab支持多数市面上常见的操作系统，包括Windows、Linux及Mac OS X，支持输入/输出的文件格式有：STL 、OBJ 、 VRML2.0、U3D、X3D、COLLADA
> MeshLab可用于各种学术和研究环境，如微生物学、文化遗产及表面重建等。

#### ICP开源库

[SLAM6D](http://slam6d.sourceforge.net/)

[Libicp](http://www.cvlibs.net/software/libicp/)

[libpointmatcher ](https://github.com/ethz-asl/libpointmatcher) :fire:

[g-icp](https://github.com/avsegal/gicp) :fire:

[n-icp](http://jacoposerafin.com/nicp/)

[splatreg](https://github.com/Archerkattri/splatreg) - registers/merges 3D Gaussian-splat scans by recovering their SE(3)/Sim(3) transform: Levenberg-Marquardt over ICP with a Gaussian-SDF residual computed directly from the target Gaussians, no meshing.

---


## Books & Tutorials    

### Books

#### Natural image

[Multiple view geometry in computer vision](https://www.robots.ox.ac.uk/~vgg/hzbook/) by Richard Hartley and Andrew Zisserman, 2004: Mathematic and geometric basis for 2D-2D and 2D-3D registration. A **must-read** for people in the field of registration. [E-book](https://github.com/DeepRobot2020/books/blob/master/Multiple View Geometry in Computer Vision (Second Edition).pdf)

[Computer Vision: A Modern Approach](http://www.informit.com/store/computer-vision-a-modern-approach-9780136085928) by David A. Forsyth, Jean Ponce:  for upper-division undergraduate- and  graduate-level courses in computer vision found in departments of  Computer Science, Computer Engineering and Electrical Engineering.

[Algebra, Topology, Differential Calculus, and Optimization Theory For Computer Science and Engineering](https://www.cis.upenn.edu/~jean/gbooks/geomath.html) by Jean Gallier and Jocelyn Quaintance. The latest book from upenn about the algebra and optimization theory.

[Three-Dimensional Computer vision-A Geometric Viewpoint](https://mitpress.mit.edu/books/three-dimensional-computer-vision)  Classical 3D computer vision textbook.

[An invitation to 3D vision](https://www.eecis.udel.edu/~cer/arv/readings/old_mkss.pdf) a self-contained introduction to the geometry of three-dimensional (3-D) vision.

#### Medical Image

Zhenhuan Zhou, et.al: [ **A software guide for medical image segmentation and registration algorithm. 医学图像分割与配准(ITK实现分册)**](https://vdisk.weibo.com/s/FQyto0RT-heb) 
Part Ⅱ introduces the most basic network and architecture of medical registration algorithms **(Chinese Version)**.

[2-D and 3-D Image Registration for Medical, Remote Sensing, and Industrial Applications](http://www.researchgate.net/profile/Rachakonda_Poojitha/post/How_to_reconstruct_a_3D_image_from_two_2D_images_of_the_same_scene_taken_from_the_same_camera/attachment/59d61d9d6cda7b8083a16a8f/AS%3A271832186327046%401441821251591/download/2-D+and+3-D+Image+Registration+for+Medical%2C+Remote+Sensing%2C+and+Industrial+Applications.pdf) by A. Ardeshir Goshtasby

[医学图像配准技术与应用](https://book.douban.com/subject/26411955/) by 吕晓琪    

[Intensity-based 2D-3D Medical Image Registration](https://blackwells.co.uk/bookshop/product/9783639119541) by Russakoff, Daniel

[Biomedical Image Registration](https://www.springer.com/gb/book/9783642143656) by Fischer, Dawant, Lorenz

[Medical Image Registration](https://wordery.com/medical-image-registration-joseph-v-hajnal-9780849300646) by  Hajnal, Joseph V.

[Deep Learning for Medical Image Analysis](https://www.elsevier.com/books/deep-learning-for-medical-image-analysis/zhou/978-0-12-810408-8) (part IV)



#### Point Cloud

[14 lectures on visual SLAM](https://github.com/gaoxiang12/slambook) By Xiang Gao and Tao Zhang and Yi Liu and Qinrui Yan.  **视觉SLAM十四讲**  视觉配准方向较易懂的入门教材。通俗讲述视觉匹配的物理模型， 数学几何基础，优化过程等。 新手必读。 [[github\]](https://github.com/gaoxiang12/slambook) [[Videos\]](https://space.bilibili.com/38737757)

[点云数据配准及曲面细分技术](https://baike.baidu.com/item/点云数据配准及曲面细分技术/10225974) by 薛耀红, 赵建平, 蒋振刚, 等   书籍内容比较过时，仅适合零基础读者阅读。推荐自行查找相关博客学习。

#### Remote Sensing


[Image Registration for Remote Sensing](https://www.amazon.com/Registration-Remote-Sensing-Jacqueline-Moigne-ebook/dp/B005252MNG/)

[2-D and 3-D Image Registration: For Medical, Remote Sensing, and Industrial Applications](www.researchgate.net/profile/Rachakonda_Poojitha/post/How_to_reconstruct_a_3D_image_from_two_2D_images_of_the_same_scene_taken_from_the_same_camera/attachment/59d61d9d6cda7b8083a16a8f/AS%3A271832186327046%401441821251591/download/2-D+and+3-D+Image+Registration+for+Medical%2C+Remote+Sensing%2C+and+Industrial+Applications.pdf) by  A. A. Goshtasby, 2005.  

[航空遥感图像配准技术](https://book.douban.com/subject/26711943/)

[基于特征的光学与SAR遥感图像配准](https://item.jd.com/12099246.html)

[基于特征的航空遥感图像配准及部件检测技术](https://item.jd.com/12576983.html)

[Introduction to Remote Sensing](https://www.amazon.com/Introduction-Remote-Sensing-Fifth-Campbell/dp/160918176X/)

[Remote Sensing and Image Interpretation](https://www.amazon.com/Remote-Sensing-Interpretation-Thomas-Lillesand/dp/111834328X/)

[Remote Sensing: Models and Methods for Image Processing](https://www.amazon.com/Remote-Sensing-Models-Methods-Processing/dp/0123694078)



### Tutorials

#### Natural image

- **[ImageRegistration](https://github.com/quqixun/ImageRegistration)** :fire:

A demo that implement image registration by matching SIFT descriptors and appling RANSAC and affine transformation.

#### Medical Image

- [**Medical Image Registration**](https://github.com/natandrade/Tutorial-Medical-Image-Registration) :fire:

- [MICCAI2019] [**learn2reg**](https://github.com/learn2reg/tutorials2019) [PDF](https://github.com/learn2reg/tutorials2019/blob/master/slides) :fire:

> Big thanks to [Yipeng Hu]( https://github.com/YipengHu ) organizing the excellent tutorial.
>
> **Description:**
>
> Medical image registration has been a cornerstone in the research fields of medical image computing and computer assisted intervention, responsible for many clinical applications. Whilst machine learning methods have long been important in developing pairwise algorithms, recently proposed deep-learning-based frameworks directly infer displacement fields without iterative optimization for unseen image pairs, using neural networks trained from large population data. These novel approaches promise to tackle several most challenging aspects previously faced by classical pairwise methods, such as high computational cost, robustness for generalization and lack of inter-modality similarity measures. 
>
> Output from several international research groups working in this area include award-winning conference presentations, high-impact journal publications, well-received open-source implementations and industrial-partnered translational projects, generating significant interests to all levels of world-wide researchers. Accessing to the experience and expertise in this inherently multidisciplinary topic can be beneficial to many in our community, especially for the next generation of young scientists, engineers and clinicians who often have only been exposed to a subset of these methodologies and applications. 
>
> We organize a tutorial including both theoretical and practical sessions, inviting expert lectures and tutoring coding for real-world examples. Three hands-on sessions guiding participants to understand and implement published algorithms using clinical imaging data. This aims to provide an opportunity for the participants to bridge the gap between expertises in medical image registration and deep learning, as well as to start a forum to discuss know-hows, challenges and future opportunities in this area.

- [MICCAI2019] [**Autograd Image Registration Laboratory**](https://github.com/airlab-unibas/MICCAITutorial2019)
- [kaggle 2018] [**X-Ray Patient Scan Registration**](https://www.kaggle.com/kmader/x-ray-patient-scan-registration)

> SimpleITK, ITK, scipy, OpenCV, Tensorflow and PyTorch all offer tools for registering images, we explore a few here to see how well they work when applied to the fairly tricky problem of registering from the same person at different time and disease points.

- [Sibgrapi 2018] **Practical Review on Medical Image Registration: from Rigid to Deep Learning based Approaches** [[PDF&Slides\]](https://github.com/natandrade/Tutorial-Medical-Image-Registration) :fire:

> A tutorial for anyone who wants to learn Medical Image Registration, by  Natan Andrade, Fabio Augusto Faria, Fábio Augusto Menocci Cappabianco

- [kaggle 2016] [**Image registration, the R way, (almost) from scratch**](https://www.kaggle.com/vicensgaitan/image-registration-the-r-way)

> There are some packages in R for image manipulation and after some test I select “imager” , based on the CImg C++, fast and providing several image processing tools.

- [MIT] [**HST.582J**](https://ocw.mit.edu/courses/health-sciences-and-technology/hst-582j-biomedical-signal-and-image-processing-spring-2007/)  Biomedical Signal and Image Processing [PDF](https://ocw.mit.edu/courses/health-sciences-and-technology/hst-582j-biomedical-signal-and-image-processing-spring-2007/lecture-notes/l16_reg1.pdf) 



#### Remote Sensing
- [Image Alignment and Stitching: A Tutorial](http://szeliski.org/papers/Szeliski_ImageAlignment_MSR-TR-2004-92.pdf)

- [Image Registration for Remote Sensing](https://ntrs.nasa.gov/archive/nasa/casi.ntrs.nasa.gov/20120008278.pdf)

- [Image Stitching](https://www.zhihu.com/question/34535199/answer/135169187)

- [The Remote Sensing Tutorial 1](https://www.ucl.ac.uk/EarthSci/people/lidunka/GEOL2014/Geophysics%2010%20-Remote%20sensing/Remote%20Sensing%20Tutorial%20Overview.htm)

- [The Remote Sensing Tutorial 2](https://www.nrcan.gc.ca/maps-tools-publications/satellite-imagery-air-photos/tutorial-fundamentals-remote-sensing/9309)
  
#### Point Cloud

- [点云配准算法说明与流程介绍](https://blog.csdn.net/Ha_ku/article/details/79755623)

- [点云配准算法介绍与比较](https://blog.csdn.net/weixin_43236944/article/details/88188532)

- [机器学习方法处理三维点云](https://blog.csdn.net/u014636245/article/details/82755966)

- [一个例子详细介绍点云配准的过程](https://www.zhihu.com/question/34170804/answer/121533317)



### Blogs

#### [图像配准指北](https://zhuanlan.zhihu.com/Image-Registration)

> [图像配准综述](https://zhuanlan.zhihu.com/p/80985475) 
>
> [基于深度学习的医学图像配准综述](https://zhuanlan.zhihu.com/p/70820773) 
>
> [基于深度学习和图像引导的医学图像配准](https://zhuanlan.zhihu.com/p/82423947) 
>
> [图像配准：从SIFT到深度学习](https://zhuanlan.zhihu.com/p/75784915) 
>
> [点云配准综述](https://zhuanlan.zhihu.com/p/91275450) 
>
> **图像配准会议介绍@** [MICCAI2019](https://zhuanlan.zhihu.com/p/87781312) / [CVPR2019](https://zhuanlan.zhihu.com/p/78798607) / [ICCV2019](https://zhuanlan.zhihu.com/p/80529725) / [NeurIPS2019](https://zhuanlan.zhihu.com/p/81658522)

[Image Registration: From SIFT to Deep Learning](https://blog.csdn.net/leoking01/article/details/115540817)



#### 点云配准

[点云配准算法的说明与流程介绍](https://blog.csdn.net/Ha_ku/article/details/79755623)

[几种点云配准算法的方法的介绍与比较](https://blog.csdn.net/weixin_43236944/article/details/88188532)

[三维点云用机器学习的方法进行处理](https://blog.csdn.net/u014636245/article/details/82755966)

[一个例子详细介绍了点云配准的过程](https://www.zhihu.com/question/34170804)

---

## Courses Seminars and Videos

### Courses

[**16-822: Geometry-based Methods in Vision**](http://www.cs.cmu.edu/~hebert/geom.html)

[VALSE 2018] [Talk: 2017以来的2D to 3D](https://zhuanlan.zhihu.com/p/38611920) by 吴毅红



### Workshops

[CVPR 2021 Image Matching: Local Features and Beyond](https://image-matching-workshop.github.io/)



[WBIR - International Workshop on Biomedical Image Registration](https://dblp.org/db/conf/wbir/index.html)

> [WBIR 2022](https://www.mevis.fraunhofer.de/en/fairs-and-conferences/2022/wbir-2022.html): Munich, Germany
>
> [WBIR 2020](https://wbir2020.org/): Portorož, Slovenia
>
> [WBIR 2018](https://wbir2018.nl/index.html): Leiden, Netherlands
>
> [WBIR 2016](http://wbir2016.doc.ic.ac.uk/): Las Vegas NV 
>
> [WBIR 2014](http://wbir2014.cs.ucl.ac.uk/): London, UK  



### Seminars



### Videos

- [Definition and Introduction to Image Registration Pre Processing Overview](https://www.youtube.com/watch?v=sGNFmAGqpZ8)

- [仿射变换与图像配准](https://www.bilibili.com/video/av52733294)（科普性视频， 比较简陋）

#### Remote Sensing
- [Registration of images of different modalities in Remote Sensing](https://youtu.be/9pPwNN-7oWU)



---


## Key Conferences/Workshops/Journals

### Conferences and Workshops

[**CVPR**](http://cvpr2020.thecvf.com/): IEEE International Conference on Computer Vision and Pattern Recognition

[**ICCV**](http://iccv2019.thecvf.com/): IEEE International Conference on Computer Vision

[**ECCV**](https://eccv2020.eu/): European Conference on Computer Vision

[**NeurIPS**]( https://nips.cc/): Conference on Neural Information Processing Systems

[**AAAI**]( http://www.aaai.org/ ): Association for the Advancement of Artificial Intelligence

[**ICML**]( https://icml.cc/): International Conference on Machine Learning

[**ICPR**]( https://www.icpr2020.it/): International Conference on Pattern Recognition

[**IJCNN**]( https://www.ijcnn.org/): International Joint Conference on Neural Networks

[**ICIP**](http://2019.ieeeicip.org/):  IEEE International Conference on Image Processing 

[**IJCAI**](https://www.ijcnn.org/): International Joint Conferences on Artificial Intelligence 

[**ICRA**](https://www.ieee-ras.org/conferences-workshops/fully-sponsored/icra/): IEEE International Conference on Robotics and Automation

[**International Conference on 3D Vision**](http://3dv19.gel.ulaval.ca/)

[**WACV**](https://wacv20.wacv.net/): Winter Conference on Applications of Computer Vision



#### Biomedical image

[**MICCAI**]( http://www.miccai.org/ ): International Conference on Medical Image Computing and Computer Assisted Intervention

[**IPMI**](http://www.wikicfp.com/cfp/servlet/event.showcfp?eventid=77376): Information Processing in Medical Imaging

[**ISBI**]( http://2020.biomedicalimaging.org/): International Symposium on Biomedical Imaging 

[**Medical Imaging SPIE**](https://spie.org/conferences-and-exhibitions/medical-imaging?SSO=1 )



#### Remote Sensing

[ISPRS-2020](http://www.isprs2020-nice.com/)



#### Point Cloud

点云配准主要应用于工业制造业的逆向工程、古文物修复、医学三维图像构建等领域。研究内容是属于计算机视觉领域的研究范畴。国际上的会议如计算机视觉三大顶会ICCV、CVPR、ECCV等都会有相关技术，除此之外，还有ACCV、BMVC、SSVM等认可度也比较高。



### Journals

[IEEE Transactions on Pattern Analysis and Machine Intelligence](https://www.computer.org/csdl/journal/tp)

[International Journal of Computer Vision](https://link.springer.com/journal/11263)

[ISPRS Journal of Photogrammetry and Remote Sensing](https://www.journals.elsevier.com/isprs-journal-of-photogrammetry-and-remote-sensing)

#### Biomedical image

[**TMI**](https://ieeexplore.ieee.org/xpl/RecentIssue.jsp?punumber=42): IEEE Transactions on Medical Imaging

[**MIA**](https://www.journals.elsevier.com/medical-image-analysis/): Medical Image Analysis

[**TIP**](https://ieeexplore.ieee.org/xpl/RecentIssue.jsp?punumber=83): IEEE Transactions on Image Processing

[**TBME**](https://tbme.embs.org/): IEEE Transactions on Biomedical Engineering

[**BOE**](https://www.osapublishing.org/boe/home.cfm): Biomedical Optics Express

[**JHBHI**](https://jbhi.embs.org/): Journal of Biomedical and Health Informatics



#### Remote Sensing

[Remote Sensing of Environment](https://www.journals.elsevier.com/remote-sensing-of-environment)

[ISPRS Journal of Photogrammetry And Remote Sensing](https://www.journals.elsevier.com/isprs-journal-of-photogrammetry-and-remote-sensing/)

[IEEE Transactions on Geoscience And Remote Sensing](https://ieeexplore.ieee.org/xpl/RecentIssue.jsp?punumber=36)

[International Journal of Applied Earth Observation and Geoinformation](https://www.journals.elsevier.com/international-journal-of-applied-earth-observation-and-geoinformation/)

[IEEE Geoscience and Remote Sensing Letters](https://ieeexplore.ieee.org/xpl/RecentIssue.jsp?punumber=8859)

[IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing](https://ieeexplore.ieee.org/xpl/tocresult.jsp?isnumber=4648334)

[Remote sensing](https://www.mdpi.com/journal/remotesensing)

[GIScience & Remote Sensing](http://www.bellpub.com/msrs/)

[Photogrammetric engineering and remote sensing](https://www.sciencedirect.com/journal/photogrammetric-engineering-and-remote-sensing)

[International journal of remote sensing](https://www.researchgate.net/journal/0143-1161_International_Journal_of_Remote_Sensing)

[Remote Sensing Letters](https://www.scimagojr.com/journalsearch.php?q=19700201680&tip=sid)

[Journal of Applied Remote Sensing](https://jars.msubmit.net/cgi-bin/main.plex)



#### Point Cloud

IEEE旗下的TPAMI，TIP等，还有SIAM Journal Image Sciences，Springer那边有IJCV


## Acknowledgments

Many thanks :heart: to all project contributors:

[![](https://opencollective.com/awesome-image-registration/contributors.svg?width=890&button=false)](https://github.com/Awesome-Image-Registration-Organization/awesome-image-registration/graphs/contributors)



Many thanks :heart: to the other awesome list:

- **[Yochengliu](https://github.com/Yochengliu)**  [awesome-point-cloud-analysis](https://github.com/Yochengliu/awesome-point-cloud-analysis) 
- **[zhulf0804](https://github.com/zhulf0804)**  [3D-PointCloud](https://github.com/zhulf0804/3D-PointCloud)
- **[NUAAXQ](https://github.com/NUAAXQ)**  [awesome-point-cloud-analysis-2022](https://github.com/NUAAXQ/awesome-point-cloud-analysis-2022)  
- [**visionxiang**](https://github.com/visionxiang)   [awesome-computational-photography](https://github.com/visionxiang/awesome-computational-photography)
- [**tzxiang**](https://github.com/tzxiang)  [awesome-image-alignment-and-stitching](https://github.com/tzxiang/awesome-image-alignment-and-stitching)  
- **[hoya012](https://github.com/hoya012)**  [deep_learning_object_detection](https://github.com/hoya012/deep_learning_object_detection)     
- [**JunMa11**](https://github.com/JunMa11) [MICCAI-OpenSourcePapers](https://github.com/JunMa11/MICCAI-OpenSourcePapers)
- **[Amusi](https://github.com/amusi)**  [awesome-object-detection](https://github.com/amusi/awesome-object-detection) 
- [**youngfish42**](https://github.com/youngfish42)  [Awesome-Federated-Learning-on-Graph-and-Tabular-Data](https://github.com/youngfish42/Awesome-Federated-Learning-on-Graph-and-Tabular-Data)  
- [**yzhao062**](https://github.com/yzhao062/)  [Anomaly Detection Learning Resources](https://github.com/yzhao062/anomaly-detection-resources)
- [**Zi LI**](https://github.com/Alison-brie) [Awesome-Medical-Image-Registration](https://github.com/Alison-brie/Awesome-Medical-Image-Registration)
