# Kivy Android 打包說明

此專案提供 `main.py`（Kivy + Camera + PyJNIus + TFLite）與 `buildozer.spec`。

## 檔案準備
請將模型放在專案根目錄：

- `best_yolov11_4_float16.tflite`
- `collision.tflite`

## 打包（Android）

```bash
pip install buildozer cython
buildozer android debug
```

若你在 Linux 首次建置，先安裝 Android 打包依賴（JDK、sdk/ndk 等）。

## 重點設定

- `requirements = python3,kivy,numpy,pyjnius`
- `android.permissions = CAMERA`
- `android.gradle_dependencies = org.tensorflow:tensorflow-lite:2.13.0`

這可讓 `org.tensorflow.lite.Interpreter` 在 Android 上可用。
