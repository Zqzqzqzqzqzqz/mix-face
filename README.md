# MixFace 平均脸实验室

一个完全在浏览器本地运行的平均脸生成器。选择多张正脸照片后，程序会识别人脸关键点、统一眼睛位置、计算平均面部结构，再通过 Delaunay 三角网格逐区变形并融合。

## 特点

- 照片不上传服务器，所有处理在浏览器内完成
- 本地 `localhost` 模式不限制照片数量；GitHub Pages 最多 100 张
- 支持 JPG、PNG、WEBP 和拖拽上传
- 自动跳过未检测到清晰正脸的图片
- 输出 720 × 720 PNG，可一键下载
- 纯静态站点，适合 GitHub Pages

## 本地运行

ES Modules 必须通过 HTTP 访问：

```bash
npm start
```

打开 `http://localhost:4173`。该地址会自动启用不限制照片数量的本地模式；服务仅监听本机回环地址，不对局域网公开。

运行几何算法测试：

```bash
npm test
```

## 算法

1. 使用 MediaPipe Face Landmarker 获取 468 个稳定的人脸关键点。
2. 以双眼中心为锚点，对每张照片进行相似变换，统一旋转、比例与位置。
3. 计算所有已对齐关键点的平均坐标。
4. 在平均坐标上进行 Delaunay 三角剖分。
5. 将每张人脸按统一网格分片仿射变形到平均结构，并对像素求平均。

实现思路参考了 [LearnOpenCV FaceAverage](https://github.com/spmallick/learnopencv/tree/master/FaceAverage)、[MediaPipe Face Mesh](https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/face_mesh.md) 以及 [mattzheng/Face_Swapping](https://github.com/mattzheng/Face_Swapping) 中的关键点对齐与三角网格变形流程。

## 隐私说明

用户选择的照片不会离开设备。网站仅从 CDN 加载 MediaPipe 的运行时代码与公开模型文件。
