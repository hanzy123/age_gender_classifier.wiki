# Keras常用函数

## 模型

### 带参数(包括普通参数和超参数)导出导入模型
```
from keras.models import load_model

model.save('my_model.h5') 
model = load_model('my_model.h5')
```
### 只导出模型结构，不导出参数
```
# save as JSON
json_string = model.to_json()

# save as YAML
yaml_string = model.to_yaml()

# model reconstruction from JSON
from keras.models import model_from_json
model = model_from_json(json_string)

# model reconstruction from YAML
from keras.models import model_from_yaml
model = model_from_yaml(yaml_string)
```
### 导出(导入)模型参数
```
model.save_weights('my_model_weights.h5')
model.load_weights('my_model_weights.h5')
```
如果两个模型的前几层结构是一样的，可以通过设定`by_name=True`将一样结构的参数给模型赋初值
模型1结构:
```
model = Sequential()
model.add(Dense(2, input_dim=3, name="dense_1"))
model.add(Dense(3, name="dense_2"))
model.save_weights(fname)
```
模型2结构:
```
model = Sequential()
model.add(Dense(2, input_dim=3, name="dense_1"))
model.add(Dense(10, name="new_dense"))
```
将模型1保存出来的参数的`dense_1`层参数赋值给模型2的`dense_1层`
```
model.load_weights(fname, by_name=True)
```

## 训练

### 回调函数

回调函数以字典logs为参数，该字典包含了一系列与当前batch或epoch相关的信息。

模型的`.fit()`中有下列参数会被记录到logs中：
- 在每个epoch的结尾处（on_epoch_end），logs将包含训练的正确率和误差，acc和loss，如果指定了验证集，还会包含验证集正确率和误差`val_acc`和`val_loss`,`val_acc`还额外需要在.compile中启用metrics=['accuracy']。
- 在每个batch的开始处（on_batch_begin）：logs包含size，即当前batch的样本数
- 在每个batch的结尾处（on_batch_end）：logs包含loss，若启用accuracy则还包含acc 

### 正确率不上升了提前结束训练
```
from keras.callbacks import EarlyStopping
# patience:能容忍多少个epoch,val_loss不变
early_stopping = EarlyStopping(monitor='val_loss', patience=2)
model.fit(X, y, validation_split=0.2, callbacks=[early_stopping])
```
### 自适应调整lr
```
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2,
              patience=5, min_lr=0.001)
model.fit(X_train, Y_train, callbacks=[reduce_lr])
```
### 重新设置learn rate
```
K.set_value(model.optimizer.lr,lr)
```

# 实战(训练性别检测模型)

### 准备数据集,载入数据
数据集根目录下train,val两个文件夹，每个文件夹里面每个类别一个子文件夹，数据准备完毕
```
path = '/root/sxwl-dataset/nas/keras_sexual_datasets/datadir/'
trn_path = path + 'train'
val_path = path + 'val'

# data augmentation 
gen = image.ImageDataGenerator(rotation_range=10, width_shift_range=0.1, 
                               height_shift_range=0.1, shear_range=0.15, 
                               zoom_range=0.1, channel_shift_range=10., 
                               horizontal_flip=True, data_format=K.image_data_format())

# 读取数据做成batch,返回`keras.preprocessing.image.DirectoryIterator`格式可以通过`.next()`
# 方法返回tuple格式的batch,在这里每个tuple格式为(16,224,224,3)
def get_batches(dirname, gen=image.ImageDataGenerator(), shuffle=True, batch_size=4, 
                class_mode='categorical',
                target_size=(224,224)):
    return gen.flow_from_directory(dirname, target_size=target_size,
                                   class_mode=class_mode, shuffle=shuffle, 
                                   batch_size=batch_size)

# 生成训练batches
trn_batches = get_batches(dirname=trn_path, gen=gen, shuffle=True, batch_size=16)

# 生成验证batches
val_batches = get_batches(dirname=val_path, shuffle=True, batch_size=16)
```

### 构建网络
```
# 每张图片进来减每个通道的均值
rn_mean = np.array([123.68, 116.779, 103.939], dtype=np.float32).reshape((1,1,3))
inp = Input((224,224,3))  
preproc = Lambda(lambda x: (x - rn_mean)[:, :, :, ::-1])(inp)

# 载入resnet50模型，include_top=False去掉原本的第一层输入层
model = ResNet50(include_top=False, input_tensor=preproc)

# 取出名为`res5b_branch2a`的层
mid_start = model.get_layer('res5b_branch2a')

# 取出模型的所有层返回list
all_layers = model.layers

# 固定从第一层到`res5b_branch2a`层中每一层的参数，不参加训练
for i in range(model.layers.index(mid_start)):
    all_layers[i].trainable = False

# 取`res5b_branch2a`的前一层，并且用模型的第一层到`res5b_branch2a`的前一层重新定义一个网络
mid_out = model.layers[model.layers.index(mid_start) - 1]
rn_top = Model(model.input, mid_out.output)

# 继续在新模型rn_top的输出层作为输入添加新的层
x = AveragePooling2D((7, 7))(rn_top.output)
x = identity_block(x, 3, [512, 512, 2048], stage=5, block='b')
x = identity_block(x, 3, [512, 512, 2048], stage=5, block='c')
x = Flatten()(x)
x = Dense(1024)(x)
x = BatchNormalization()(x)
x = Dropout(0.25)(x)
x = Dense(1024)(x)
x = BatchNormalization()(x)
x = Dropout(0.2)(x)
x = Dense(2, activation='softmax')(x)  # 表示以x为输入，添加Dense层，x表示的是一层

# 得到新模型
final_model = Model(rn_top.input, x)
```

### 训练网络
```
# set the super-parameter
final_model.compile(optimizer=Adam(lr=0.001), 
                    loss='categorical_crossentropy', 
                    metrics=['accuracy'])

trn_steps = trn_batches.samples // trn_batches.batch_size + 1
val_steps = val_batches.samples // val_batches.batch_size + 1

# 把所有的数据分成4组epoch
nb_epoch = 4

# 开始训练
final_model.fit_generator(trn_batches, steps_per_epoch=trn_steps,
                          nb_epoch=nb_epoch, 
                          validation_data=val_batches,
                          validation_steps = val_steps,
                          callbacks=[early_stopping])
```