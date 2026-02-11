[app]
title = KivyCollisionPredictor
package.name = kivycollision
package.domain = org.example
source.dir = .
source.include_exts = py,png,jpg,kv,atlas,tflite
version = 1.0.0
requirements = python3,kivy,numpy,pyjnius
orientation = landscape
fullscreen = 0

# Android permissions
android.permissions = CAMERA

# TensorFlow Lite Java runtime
android.gradle_dependencies = org.tensorflow:tensorflow-lite:2.13.0

# Keep logs for debugging
log_level = 2

[buildozer]
warn_on_root = 1
