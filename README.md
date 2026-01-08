# Temporally Consistent Object IDs in VITA

Video instance segmentation models like VITA excel at identifying objects within individual frames but often struggle to maintain consistent object identities across time, leading to ID switches where the same object receives different labels in subsequent frames. This project addresses this limitation by integrating a temporal association module inspired by TCOVIS methods into VITA's architecture. The module learns to associate object tokens across frames through learned embeddings, a memory bank with exponential moving average updates, and Hungarian algorithm-based optimal matching.

Our implementation features a lightweight 2-layer MLP embedding head that generates comparable instance representations over time, enabling robust temporal consistency without extensive architectural changes. The temporal association module operates as a post-processing tracker that works with pre-computed segmentations, making it practical for individual research efforts while maintaining research validity. This approach focuses on the core challenge of temporal object association rather than full model retraining.

The project aims to achieve over 30% reduction in ID switches (IDSW) while preserving region similarity (J) and boundary accuracy (F) scores on standard benchmarks like YouTube-VIS and YouTube-VOS. By maintaining consistent global object IDs through online assignment and motion-aware matching, this work contributes to more reliable video understanding systems for applications in video editing, augmented reality, and autonomous driving.

## Resources

- **[Report](https://drive.google.com/file/d/1DZahKQqKB0zEfvRJVgFYd0SLVmWfZgZA/view?usp=sharing)** - Detailed technical documentation and experimental results
- **[Presentation](https://docs.google.com/presentation/d/1E3iiwQ9TAJtQfHSYlHoIU9MbhYvj6Jllq9HRBhUoMLU/edit?usp=sharing)** - Overview slides of the approach and findings

## Implementation

Built with PyTorch and detectron2, integrating temporal consistency into VITA's object-token paradigm through learned embeddings and memory-based association.
