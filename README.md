# distence_estimate



## 🧠 Introduction

![](https://i.postimg.cc/YCYsSNHP/tu-pian1.png)

**Addressing the limitations of existing methods that primarily focus on azimuth and elevation estimation—and where distance estimation typically relies on three-dimensional arrays—this paper proposes a near-field sound source distance estimation method based on direct-path phase differences.
By fully accounting for the spherical wave propagation characteristics of near-field sound, the proposed method implicitly encodes distance information within the distribution patterns of direct-path inter-channel phase differences. A deep neural network is utilized to learn and estimate these phase differences, thereby achieving an implicit representation of the sound source distance. Subsequently, the predicted phase differences are subjected to inner product matching against a set of theoretical candidate phase difference templates. This process constructs a three-dimensional spatial spectrum encompassing azimuth, elevation, and distance dimensions, enabling precise distance estimation via peak search. Furthermore, to reduce the computational complexity associated with searching the 3D spatial spectrum, a coarse-to-fine two-stage scanning strategy is designed, which significantly improves computational efficiency while maintaining localization accuracy.**

## 🛠️ Environment



```
pip3 install -r requirements.txt
```



## 🌟 Datasets



Get the Librispeech dataset from [https://www.openslr.org/12](https://drive.google.com/drive/folders/1OnLkDpqMtNJy0DRS6YsKKbSqQiiUSgro?usp=sharing)



## 📌 Structure



```
├── src
│ └── BaseLearner.ipynb 
│ └── DataGeneration.py
│ ...
```





