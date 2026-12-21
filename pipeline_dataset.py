import numpy as np



line = "-" * 50

# ==================================================
# 1. Создание исходного датасета
# ==================================================

print("\n1. Создание исходного датасета")
print(line)

def create_dataset(rows,cols,seed=500):
    rnd = np.random.default_rng(seed)

    array = rnd.integers(0, 500, size=(rows, cols))
    array = array.astype(np.float64)
    print("Исходный Shape:", array.shape)
    print("Dtype:", array.dtype)
    return array


# ==================================================
# 2. Добавление пропусков, выбросов и дубликатов
# ==================================================

print("\n2. Добавление пропусков, выбросов и дубликатов")
print(line)
def add_defects(array):

    # Добавление пропусков
    array[1, 2] = np.nan
    array[0, 1] = np.nan

    # Добавление выбросов
    array[0, 7] = 1000
    array[1, 7] = 1000

    # Добавление дублирующихся строк
    duplicates = array[:5].copy()
    duplicates2 = array[:1].copy()

    array = np.concatenate((array, duplicates), axis=0)
    array = np.concatenate((array, duplicates2), axis=0)
    print("Shape:", array.shape)
    print("Количество пропусков:", np.isnan(array).sum())
    return array


# ==================================================
# 3. Удаление дубликатов и заполнение пропусков
# ==================================================

print("\n3. Удаление дубликатов и заполнение пропусков")
print(line)
def remove_duplicates(array):
    """ Удаление дублирующихся строк"""
    array = np.unique(array, axis=0)
    return array

def fill_missing(array):
    """Заполнение пропусков медианами столбцов"""
    median = np.nanmedian(array, axis=0)

    array = np.where(np.isnan(array), median, array)

    print("Shape после очистки:", array.shape)
    print("Оставшиеся пропуски:", np.isnan(array).sum())
    print("Медианы столбцов:", median)
    return array


# ==================================================
# 4. Поиск и обработка выбросов через IQR
# ==================================================
def clip_outliers(array):
    print("\n4. Поиск и обработка выбросов")
    print(line)

    Q1, Q3 = np.percentile(array, [25, 75], axis=0)

    IQR = Q3 - Q1

    L = Q1 - 1.5 * IQR
    U = Q3 + 1.5 * IQR

    # Поиск выбросов
    mask = (array < L) | (array > U)

    print("Выбросы:", array[mask])
    print("Количество выбросов:", mask.sum())

    # Ограничение выбросов
    array = np.clip(array, L, U)

    print("Оставшиеся выбросы:", np.sum((array < L) | (array > U)))
    return array

# ==================================================
# 5. Стандартизация признаков
# ==================================================

def standardize(array):
    print("\n5. Стандартизация признаков")
    print(line)

    avg_el = np.mean(array, axis=0)
    std_el = np.std(array, axis=0)

    stdt_el = np.subtract(array, avg_el)
    array = np.divide(stdt_el, std_el)

    # Проверка стандартизации
    print("Mean:", np.round(np.mean(array, axis=0), 5))
    print("Std:", np.round(np.std(array, axis=0), 5))
    return array

# ==================================================
# 6. Перемешивание и разделение на Train и Test
# ==================================================
def train_test_split(array,ratio=0.8,seed=500):
    print("\n6. Перемешивание и разделение данных")
    print(line)
    rnd = np.random.default_rng(seed)
    array_shuffle = rnd.permutation(array)

    split = int(array_shuffle.shape[0] * ratio)

    train = array_shuffle[:split]
    test = array_shuffle[split:]

    print("Train Shape:", train.shape)
    print("Test Shape:", test.shape)
    return train,test

# ==================================================
# 7. Статистика обучающей выборки
# ==================================================
def show_statistics(train):
    print("\n7. Статистика обучающей выборки")
    print(line)

    mean = np.mean(train, axis=0)
    std = np.std(train, axis=0)

    print("Train Mean:", mean)
    print("Train Std:", std)

    return mean, std

# ==================================================
# 8. Сохранение обработанных данных
# ==================================================
def save_dataset(train,test,filename):
    print("\n8. Сохранение данных")
    print(line)

    # Формат NPY
    np.save("train.npy", train)
    np.save("test.npy", test)

    # Формат NPZ
    np.savez(
        f"{filename}.npz",
        train=train,
        test=test
    )

    # Формат CSV
    np.savetxt("train.csv", train, delimiter=",")
    np.savetxt("test.csv", test, delimiter=",")

    print("Данные успешно сохранены!")


if __name__ == "__main__":

    array = create_dataset(1000, 8, seed=500)

    array = add_defects(array)

    array = remove_duplicates(array)

    array = fill_missing(array)

    array = clip_outliers(array)

    array = standardize(array)

    train, test = train_test_split(array, ratio=0.8, seed=500)

    mean, std = show_statistics(train)

    save_dataset(train, test, filename="dataset")