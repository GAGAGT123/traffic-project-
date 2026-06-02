import cv2
import numpy as np
import os
import sys
import tensorflow as tf
from sklearn.model_selection import train_test_split

# الإعدادات الأساسية
EPOCHS = 10
IMG_WIDTH = 30
IMG_HEIGHT = 30
NUM_CATEGORIES = 43
TEST_SIZE = 0.4


def main():
    # التحقق من المدخلات
    if len(sys.argv) not in [2, 3]:
        sys.exit("Usage: python traffic.py data_directory [model.h5]")

    # تحميل الصور والتصنيفات
    print("Loading data...")
    images, labels = load_data(sys.argv[1])
    print(f"Loaded {len(images)} images")

    # تجهيز البيانات للتدريب
    labels = tf.keras.utils.to_categorical(labels)
    x_train, x_test, y_train, y_test = train_test_split(
        np.array(images), np.array(labels), test_size=TEST_SIZE
    )

    # بناء النموذج
    model = get_model()
    print(model.summary())

    # تدريب النموذج
    print("Training model...")
    model.fit(x_train, y_train, epochs=EPOCHS)

    # تقييم النموذج
    print("Evaluating model...")
    model.evaluate(x_test, y_test, verbose=2)

    # حفظ النموذج لو المستخدم طلب
    if len(sys.argv) == 3:
        filename = sys.argv[2]
        model.save(filename)
        print(f"Model saved to {filename}.")


def load_data(data_dir):
    """
    تحميل الصور من المجلد
    """
    images = []
    labels = []
    
    # لف على كل تصنيف (0 إلى 42)
    for category in range(NUM_CATEGORIES):
        category_path = os.path.join(data_dir, str(category))
        
        # تأكد إن المجلد موجود
        if not os.path.isdir(category_path):
            print(f"Warning: Directory {category_path} not found")
            continue
        
        # لف على كل صورة في المجلد
        for filename in os.listdir(category_path):
            # شيك إن الملف صورة
            if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.ppm')):
                file_path = os.path.join(category_path, filename)
                
                # اقرأ الصورة
                img = cv2.imread(file_path)
                
                if img is not None:
                    # غير حجم الصورة
                    img_resized = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
                    
                    # حول الألوان
                    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                    
                    # ضيف الصورة والتصنيف
                    images.append(img_rgb)
                    labels.append(category)
    
    return (images, labels)


def get_model():
    """
    بناء نموذج عصبي للتعرف على الصور
    """
    model = tf.keras.models.Sequential([
        # طبقة أولى - تتعرف على الخطوط البسيطة
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', 
                               input_shape=(IMG_WIDTH, IMG_HEIGHT, 3)),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
        
        # طبقة تانية - تتعرف على أشكال بسيطة
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
        
        # طبقة ثالثة - تتعرف على أشكال معقدة
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
        
        # تحويل البيانات لشكل مسطح
        tf.keras.layers.Flatten(),
        
        # Dropout - لمنع overfitting
        tf.keras.layers.Dropout(0.5),
        
        # طبقة مخفية
        tf.keras.layers.Dense(256, activation='relu'),
        
        # طبقة الإخراج - 43 تصنيف
        tf.keras.layers.Dense(NUM_CATEGORIES, activation='softmax')
    ])
    
    # تجميع النموذج
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


if __name__ == "__main__":
    main()
