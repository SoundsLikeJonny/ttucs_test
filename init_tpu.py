import tensorflow as tf
def init_tpu():
        return tf.distribute.get_strategy()

strategy = init_tpu()
print("TF version:", tf.__version__)
print("Physical devices:", tf.config.list_physical_devices())
print("GPU devices:", tf.config.list_physical_devices('GPU'))

