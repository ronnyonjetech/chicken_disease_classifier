#!/bin/bash
set -e

# Enable TensorFlow eager execution and run main.py
python - <<EOF
import tensorflow as tf
tf.config.run_functions_eagerly(True)
EOF

echo "Starting ML pipeline..."
python main.py

echo "ML pipeline finished. Starting app..."
python app.py

