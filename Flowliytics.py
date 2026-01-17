# #SIMPAN MODEL DALAM JOBLIB
import random
import joblib
from collections import Counter
import pandas as pd
import sys
import os
from PIL import Image

# Define your classes: DecisionTree and RandomForest
class DecisionTree:
    def __init__(self, max_depth=10, min_samples_split=2, n_features=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_features = n_features
        self.tree = None

    def fit(self, X, y):
        self.tree = self._build_tree(X, y)

    def _build_tree(self, X, y, depth=0):
        n_samples = len(y)
        n_labels = len(set(y))

        if depth >= self.max_depth or n_samples < self.min_samples_split or n_labels == 1:
            return self._most_common_label(y)

        n_features = self.n_features or len(X[0])
        feature_idxs = random.sample(range(len(X[0])), n_features)

        best_feature, best_thresh = self._best_split(X, y, feature_idxs)

        if best_feature is None:
            return self._most_common_label(y)

        left_idxs, right_idxs = self._split(X, best_feature, best_thresh)
        left_tree = self._build_tree([X[i] for i in left_idxs], [y[i] for i in left_idxs], depth + 1)
        right_tree = self._build_tree([X[i] for i in right_idxs], [y[i] for i in right_idxs], depth + 1)

        return {"feature": best_feature, "threshold": best_thresh, "left": left_tree, "right": right_tree}

    def _best_split(self, X, y, feature_idxs):
        best_gain = -1
        split_idx, split_thresh = None, None

        for feature_idx in feature_idxs:
            thresholds = set(row[feature_idx] for row in X)
            for threshold in thresholds:
                left_idxs, right_idxs = self._split(X, feature_idx, threshold)

                if len(left_idxs) == 0 or len(right_idxs) == 0:
                    continue

                gain = self._information_gain(y, left_idxs, right_idxs)
                if gain > best_gain:
                    best_gain = gain
                    split_idx = feature_idx
                    split_thresh = threshold

        return split_idx, split_thresh

    def _split(self, X, feature_idx, threshold):
        left_idxs = [i for i, row in enumerate(X) if row[feature_idx] <= threshold]
        right_idxs = [i for i, row in enumerate(X) if row[feature_idx] > threshold]
        return left_idxs, right_idxs

    def _information_gain(self, y, left_idxs, right_idxs):
        parent_entropy = self._entropy(y)
        n = len(y)
        n_left, n_right = len(left_idxs), len(right_idxs)

        if n_left == 0 or n_right == 0:
            return 0

        left_entropy = self._entropy([y[i] for i in left_idxs])
        right_entropy = self._entropy([y[i] for i in right_idxs])

        child_entropy = (n_left / n) * left_entropy + (n_right / n) * right_entropy
        return parent_entropy - child_entropy

    def _entropy(self, y):
        counts = {}
        for label in y:
            counts[label] = counts.get(label, 0) + 1
        probabilities = [count / len(y) for count in counts.values()]
        return -sum(p * (p ** 0.5) for p in probabilities)

    def _most_common_label(self, y):
        counts = {}
        for label in y:
            counts[label] = counts.get(label, 0) + 1
        return max(counts, key=counts.get)

    def predict(self, X):
        return [self._traverse_tree(row, self.tree) for row in X]

    def _traverse_tree(self, row, tree):
        if not isinstance(tree, dict):
            return tree

        feature, threshold = tree["feature"], tree["threshold"]
        if row[feature] <= threshold:
            return self._traverse_tree(row, tree["left"])
        return self._traverse_tree(row, tree["right"])


class RandomForest:
    def __init__(self, n_trees=10, max_depth=10, min_samples_split=2, n_features=None):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_features = n_features
        self.trees = []

    def fit(self, X, y):
        self.trees = []
        for _ in range(self.n_trees):
            tree = DecisionTree(max_depth=self.max_depth,
                                min_samples_split=self.min_samples_split,
                                n_features=self.n_features)
            X_sample, y_sample = self._bootstrap_samples(X, y)
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

    def _bootstrap_samples(self, X, y):
        n_samples = len(X)
        idxs = [random.randint(0, n_samples - 1) for _ in range(n_samples)]
        X_sample = [X[i] for i in idxs]
        y_sample = [y[i] for i in idxs]
        return X_sample, y_sample

    def _most_common_label(self, y):
        counter = Counter(y)
        return counter.most_common(1)[0][0]

    def predict(self, X):
        tree_predictions = [tree.predict(X) for tree in self.trees]
        tree_preds = list(zip(*tree_predictions))  # Transpose predictions
        predictions = [self._most_common_label(pred) for pred in tree_preds]
        return predictions


# Example usage with a dataset:
def train_test_split(X, y, test_size=0.2, random_state=None):
    if random_state is not None:
        random.seed(random_state)

    data = list(zip(X, y))
    random.shuffle(data)

    split_idx = int(len(data) * (1 - test_size))
    train_data, test_data = data[:split_idx], data[split_idx:]

    X_train, y_train = zip(*train_data)
    X_test, y_test = zip(*test_data)

    return list(X_train), list(X_test), list(y_train), list(y_test)


def accuracy(y_true, y_pred):
    correct = sum(yt == yp for yt, yp in zip(y_true, y_pred))
    return correct / len(y_true)


# Load dataset
data = pd.read_csv('D:/PROJECT/assets/PCOS_prediction.csv')

# Preprocess dataset
X = data.drop(['PCOS (Y/N)', 'Unnamed: 0'], axis=1).values.tolist()
y = data['PCOS (Y/N)'].tolist()

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1234)

# Train and predict
clf = RandomForest(n_trees=20)
clf.fit(X_train, y_train)
predictions = clf.predict(X_test)

# Calculate accuracy
acc = accuracy(y_test, predictions)
print(f"Accuracy: {acc:.2f}")

# Save the trained model to a joblib file
joblib.dump(clf, 'random_forest_model.joblib')

# Load the model back (example)
clf_loaded = joblib.load('random_forest_model.joblib')

# Predict with the loaded model
predictions_loaded = clf_loaded.predict(X_test)
acc_loaded = accuracy(y_test, predictions_loaded)
print(f"Accuracy of loaded model: {acc_loaded:.2f}")

import joblib

def modelprediction():
    clf_loaded = joblib.load('random_forest_model.joblib')
    my_gui.get6("") 
    user_data = my_gui.get_jawaban()

    if user_data is None:
        return  

    print("Data untuk prediksi:", user_data) 

    try:
        prediction_result = clf_loaded.predict(user_data)
        print("Hasil prediksi:", prediction_result)
    except Exception as e:
        messagebox.showerror("Error", f"Kesalahan prediksi: {e}")
        return

    global prediction
    prediction = prediction_result
    my_gui.hasil()




from tkinter import *
import tkinter as tk
from PIL import Image, ImageTk
from tkinter import Tk, Frame, Label, Button, PhotoImage
from tkinter import messagebox


class MyFirstGUI:
    def __init__(self, root):
        self.root = root
        self.mainframe = Frame(root)
        root.title("Flowliytics")
        root.geometry('1920x1080')
        root.state("normal")

        self.jawaban = {}

       # Ukuran tetap untuk frame
        frame_width = 1366
        frame_height = 768# Tentukan ukuran jendela sesuai kebutuhan
        self.mainframe = Frame(self.root, bg='#06010a', width=frame_width, height=frame_height)
        self.mainframe.place(relx=0.5, rely=0.5, anchor=CENTER)  # Letakkan frame di tengah
        self.home()

    def clear_frame(self):
        for widget in self.mainframe.winfo_children():
            widget.destroy()

    def home(self):
        self.clear_frame()
        self.jawaban.clear()

        new_width = 1366
        new_height = 768

        img1 = Image.open("D:/PROJECT/Image/Home.png")
        img1 = img1.resize((new_width, new_height))
        self.img1 = ImageTk.PhotoImage(img1)

        label = Label(self.mainframe, image=self.img1, bg='white')
        label.pack(anchor="center")

        self.button_start = Button(self.mainframe, text="START", font=('Poppins',22,'bold'), fg="#ca6380", command=self.soal1, bg="white", activebackground="white", cursor="hand2", borderwidth=0, highlightthickness=0)
        self.button_start.place(relwidth=0.17, relheight=0.08 , relx=0.418 , rely=0.62)


    def soal1(self):
        self.clear_frame()

        new_width = 1366
        new_height = 768

        img1 = Image.open("D:/PROJECT/Image/Soal 1.png")
        img1 = img1.resize((new_width, new_height))
        self.img1 = ImageTk.PhotoImage(img1)

        label = Label(self.mainframe, image=self.img1, bg='white')
        label.pack(anchor="center")

        # FORM SOAL
        self.entryberat = Entry(self.mainframe, width=30, fg='pink', border=0, bg='white', font=('Poppins', 15, 'bold'))
        self.entryberat.place(relwidth=0.316, relheight=0.068 , relx=0.155 , rely=0.4568)
        self.entryberat.insert(0, self.jawaban.get("berat", "Masukkan berat badan (kg)"))
        self.entryberat.bind("<FocusIn>", lambda e: self.entryberat.delete(0, "end"))

        self.entrytinggi = Entry(self.mainframe, width=30, fg='pink', border=0, bg='white', font=('Poppins', 15, 'bold'))
        self.entrytinggi.place(relwidth=0.316, relheight=0.068 , relx=0.155 , rely=0.6268)
        self.entrytinggi.insert(0, self.jawaban.get("tinggi", "Masukkan tinggi badan (cm)"))
        self.entrytinggi.bind("<FocusIn>", lambda e: self.entrytinggi.delete(0, "end"))

        self.entrypanggul = Entry(self.mainframe, width=30, fg='pink', border=0, bg='white', font=('Poppins', 15, 'bold'))
        self.entrypanggul.place(relwidth=0.316, relheight=0.068 , relx=0.535 , rely=0.4568)
        self.entrypanggul.insert(0, self.jawaban.get("panggul", "Masukkan ukuran panggul (inch)"))
        self.entrypanggul.bind("<FocusIn>", lambda e: self.entrypanggul.delete(0, "end"))

        self.entrypinggang = Entry(self.mainframe, width=30, fg='pink', border=0, bg='white', font=('Poppins', 15, 'bold'))
        self.entrypinggang.place(relwidth=0.316, relheight=0.068, relx=0.535, rely=0.6268)
        self.entrypinggang.insert(0, self.jawaban.get("pinggang", "Masukkan ukuran pinggang (inch)"))
        self.entrypinggang.bind("<FocusIn>", lambda e: self.entrypinggang.delete(0, "end"))

        # BUTTON
        self.frame2 = Frame(self.mainframe, bg="#7754d0", highlightthickness=0)
        self.frame2.place(relwidth=0.105, relheight=0.12 , relx=0.047 , rely=0.85)
        self.frm2 = ImageTk.PhotoImage(Image.open("D:/PROJECT/Image/Panah Kiri.png"))
        self.arrow_kiri1 = Button(self.frame2, image=self.frm2, command=lambda: self.get1("kiri"), bg="#764ec5", activebackground="#764ec5", borderwidth=0, highlightthickness=0, cursor="hand2")
        self.arrow_kiri1.place(relwidth=1, relheight=1 , relx=0 , rely=0)

        self.frame3 = Frame(self.mainframe, bg="#7754d0", highlightthickness=0)
        self.frame3.place(relwidth=0.105, relheight=0.12 , relx=0.847 , rely=0.85)
        self.frm3 = ImageTk.PhotoImage(Image.open("D:/PROJECT/Image/Panah Kanan.png"))
        self.arrow_kanan1 = Button(self.frame3, image=self.frm3, command=lambda: self.get1("kanan"), borderwidth=0, highlightthickness=0, cursor="hand2")
        self.arrow_kanan1.place(relwidth=1, relheight=1 , relx=0 , rely=0)


    def soal2(self):
        self.clear_frame()

        new_width = 1366
        new_height = 768

        img1 = Image.open("D:/PROJECT/Image/Soal 2.png")
        img1 = img1.resize((new_width, new_height))
        self.img1 = ImageTk.PhotoImage(img1)

        label = Label(self.mainframe, image=self.img1, bg='white')
        label.pack(anchor="center")

        # FORM SOAL
        self.cycle_var = StringVar(value=self.jawaban.get("kondisicycle", "Pilih Kondisi Cycle"))
        self.entrycycle = OptionMenu(self.mainframe, self.cycle_var, "Teratur","Tidak Teratur")
        self.entrycycle.config(width=50, fg="pink", bg="white", font=("Poppins", 15, "bold"), activebackground="white", borderwidth=0, highlightthickness=0)
        self.entrycycle.place(relwidth=0.316, relheight=0.068, relx=0.155, rely=0.4568)

        self.entrydenyut = Entry(self.mainframe, width=30, fg='pink', border=0, bg='white', font=('Poppins', 15, 'bold'))
        self.entrydenyut.place(relwidth=0.316, relheight=0.068 , relx=0.535 , rely=0.4568)
        self.entrydenyut.insert(0, self.jawaban.get("denyutnadi", "Masukkan denyut nadi"))
        self.entrydenyut.bind("<FocusIn>", lambda e: self.entrydenyut.delete(0, "end"))

        self.entryendometrium = Entry(self.mainframe, width=30, fg='pink', border=0, bg='white', font=('Poppins', 15, 'bold'))
        self.entryendometrium.place(relwidth=0.316, relheight=0.068 , relx=0.345 , rely=0.6268)
        self.entryendometrium.insert(0, self.jawaban.get("endometrium", 'Masukkan ukuran endometrium (mm)'))
        self.entryendometrium.bind("<FocusIn>", lambda e: self.entryendometrium.delete(0, "end"))

        # BUTTON
        self.frame4 = Frame(self.mainframe, bg="#7754d0", highlightthickness=0)
        self.frame4.place(relwidth=0.105, relheight=0.12, relx=0.047 , rely=0.85)
        self.frm4 = ImageTk.PhotoImage(Image.open("D:/PROJECT/Image/Panah Kiri.png"))
        self.arrow_kiri2 = Button(self.frame4, image=self.frm4, command=lambda: self.get2("kiri"), bg="#764ec5", activebackground="#764ec5", borderwidth=0, highlightthickness=0, cursor="hand2")
        self.arrow_kiri2.place(relwidth=1, relheight=1 , relx=0 , rely=0)

        self.frame5 = Frame(self.mainframe, bg="#7754d0", highlightthickness=0)
        self.frame5.place(relwidth=0.105, relheight=0.12, relx=0.847 , rely=0.85)
        self.frm5 = ImageTk.PhotoImage(Image.open("D:/PROJECT/Image/Panah Kanan.png"))
        self.arrow_kanan2 = Button(self.frame5, image=self.frm5, command=lambda: self.get2("kanan"), borderwidth=0, highlightthickness=0, cursor="hand2")
        self.arrow_kanan2.place(relwidth=1, relheight=1 , relx=0 , rely=0)


    def soal3(self):
        self.clear_frame()

        new_width = 1366
        new_height = 768

        img1 = Image.open("D:/PROJECT/Image/Soal 3.png")
        img1 = img1.resize((new_width, new_height))
        self.img1 = ImageTk.PhotoImage(img1)

        label = Label(self.mainframe, image=self.img1, bg='white')
        label.pack(anchor="center")

        # FORM SOAL
        self.gendut_var = StringVar(value=self.jawaban.get("gendut", "Pilih Ya/Tidak"))
        self.entrygendut = OptionMenu(self.mainframe, self.gendut_var, "Ya", "Tidak")
        self.entrygendut.config(width=200, fg="pink", bg="white", font=("Poppins", 20, "bold"), activebackground="white", borderwidth=0, highlightthickness=0)
        self.entrygendut.place(relwidth=0.72, relheight=0.068, relx=0.14, rely=0.355)

        self.rambut_var = StringVar(value=self.jawaban.get("rambut", "Pilih Ya/Tidak"))
        self.entryrambut = OptionMenu(self.mainframe, self.rambut_var, "Ya", "Tidak")
        self.entryrambut.config(width=200, fg="pink", bg="white", font=("Poppins", 20, "bold"), activebackground="white", borderwidth=0, highlightthickness=0)
        self.entryrambut.place(relwidth=0.72, relheight=0.068, relx=0.14, rely=0.523)

        self.kulit_var = StringVar(value=self.jawaban.get("kulit", "Pilih Ya/Tidak"))
        self.entrykulit = OptionMenu(self.mainframe, self.kulit_var, "Ya", "Tidak")
        self.entrykulit.config(width=200, fg="pink", bg="white", font=("Poppins", 20, "bold"), activebackground="white", borderwidth=0, highlightthickness=0)
        self.entrykulit.place(relwidth=0.72, relheight=0.068, relx=0.14, rely=0.6855)

        # BUTTON
        self.frame6 = Frame(self.mainframe, bg="#7754d0", highlightthickness=0)
        self.frame6.place(relwidth=0.105, relheight=0.12 , relx=0.047 , rely=0.85)
        self.frm6 = ImageTk.PhotoImage(Image.open("D:/PROJECT/Image/Panah Kiri.png"))
        self.arrow_kiri3 = Button(self.frame6, image=self.frm6, command=lambda: self.get3("kiri"), bg="#764ec5", activebackground="#764ec5", borderwidth=0, highlightthickness=0, cursor="hand2")
        self.arrow_kiri3.place(relwidth=1, relheight=1 , relx=0 , rely=0)

        self.frame7 = Frame(self.mainframe, bg="#7754d0", highlightthickness=0)
        self.frame7.place(relwidth=0.105, relheight=0.12 , relx=0.847 , rely=0.85)
        self.frm7 = ImageTk.PhotoImage(Image.open("D:/PROJECT/Image/Panah Kanan.png"))
        self.arrow_kanan3 = Button(self.frame7, image=self.frm7, command=lambda: self.get3("kanan"), borderwidth=0, highlightthickness=0, cursor="hand2")
        self.arrow_kanan3.place(relwidth=1, relheight=1 , relx=0 , rely=0)

    def soal4(self):
        self.clear_frame()

        new_width = 1366
        new_height = 768

        img1 = Image.open("D:/PROJECT/Image/Soal 4.png")
        img1 = img1.resize((new_width, new_height))
        self.img1 = ImageTk.PhotoImage(img1)

        label = Label(self.mainframe, image=self.img1, bg='white')
        label.pack(anchor="center")

        # FORM SOAL
        self.rontok_var = StringVar(value=self.jawaban.get("rontok", "Pilih Ya/Tidak"))
        self.entryrontok = OptionMenu(self.mainframe, self.rontok_var, "Ya", "Tidak")
        self.entryrontok.config(width=200, fg="pink", bg="white", font=("Poppins", 20, "bold"), activebackground="white", borderwidth=0, highlightthickness=0)
        self.entryrontok.place(relwidth=0.72, relheight=0.068, relx=0.14, rely=0.355)

        self.jerawat_var = StringVar(value=self.jawaban.get("jerawat", "Pilih Ya/Tidak"))
        self.entryjerawat = OptionMenu(self.mainframe, self.jerawat_var, "Ya", "Tidak")
        self.entryjerawat.config(width=200, fg="pink", bg="white", font=("Poppins", 20, "bold"), activebackground="white", borderwidth=0, highlightthickness=0)
        self.entryjerawat.place(relwidth=0.72, relheight=0.068, relx=0.14, rely=0.523)

        self.makanan_var = StringVar(value=self.jawaban.get("makanan", "Pilih Ya/Tidak"))
        self.entrymakanan = OptionMenu(self.mainframe, self.makanan_var, "Ya", "Tidak")
        self.entrymakanan.config(width=200, fg="pink", bg="white", font=("Poppins", 20, "bold"), activebackground="white", borderwidth=0, highlightthickness=0)
        self.entrymakanan.place(relwidth=0.72, relheight=0.068, relx=0.14, rely=0.6855)

        # BUTTON
        self.frame8 = Frame(self.mainframe, bg="#7754d0", highlightthickness=0)
        self.frame8.place(relwidth=0.105, relheight=0.12 , relx=0.047 , rely=0.85)
        self.frm8 = ImageTk.PhotoImage(Image.open("D:/PROJECT/Image/Panah Kiri.png"))
        self.arrow_kiri4 = Button(self.frame8, image=self.frm8, command=lambda: self.get4("kiri"), bg="#764ec5", activebackground="#764ec5", borderwidth=0, highlightthickness=0, cursor="hand2")
        self.arrow_kiri4.place(relwidth=1, relheight=1 , relx=0 , rely=0)

        self.frame9 = Frame(self.mainframe, bg="#7754d0", highlightthickness=0)
        self.frame9.place(relwidth=0.105, relheight=0.12 , relx=0.847 , rely=0.85)
        self.frm9 = ImageTk.PhotoImage(Image.open("D:/PROJECT/Image/Panah Kanan.png"))
        self.arrow_kanan4 = Button(self.frame9, image=self.frm9, command=lambda: self.get4("kanan"), borderwidth=0, highlightthickness=0, cursor="hand2")
        self.arrow_kanan4.place(relwidth=1, relheight=1 , relx=0 , rely=0)


    def soal5(self):
        self.clear_frame()

        new_width = 1366
        new_height = 768

        img1 = Image.open("D:/PROJECT/Image/Soal 5.png")
        img1 = img1.resize((new_width, new_height))
        self.img1 = ImageTk.PhotoImage(img1)

        label = Label(self.mainframe, image=self.img1, bg='white')
        label.pack(anchor="center")

        # FORM SOAL
        self.entryfolliclel= Entry(self.mainframe, width=30, fg='pink', border=0, bg='white', font=('Poppins', 12, 'bold'))
        self.entryfolliclel.place(relwidth=0.316, relheight=0.068 , relx=0.155 , rely=0.4568)
        self.entryfolliclel.insert(0, self.jawaban.get("folliclel", "Masukkan jumlah folikel pada ovarium kiri"))
        self.entryfolliclel.bind("<FocusIn>", lambda e: self.entryfolliclel.delete(0, "end"))

        self.entryfollicler = Entry(self.mainframe, width=30, fg='pink', border=0, bg='white', font=('Poppins', 12, 'bold'))
        self.entryfollicler.place(relwidth=0.316, relheight=0.068 , relx=0.155 , rely=0.6268)
        self.entryfollicler.insert(0, self.jawaban.get("follicler", "Masukkan jumlah folikel pada ovarium kanan"))
        self.entryfollicler.bind("<FocusIn>", lambda e: self.entryfollicler.delete(0, "end"))

        self.entryfsizel = Entry(self.mainframe, width=30, fg='pink', border=0, bg='white', font=('Poppins', 12, 'bold'))
        self.entryfsizel.place(relwidth=0.316, relheight=0.068 , relx=0.535 , rely=0.4568)
        self.entryfsizel.insert(0, self.jawaban.get("fsizel", "Ukuran rata-rata folikel pada ovarium kiri (mm)"))
        self.entryfsizel.bind("<FocusIn>", lambda e: self.entryfsizel.delete(0, "end"))

        self.entryfsizer = Entry(self.mainframe, width=30, fg='pink', border=0, bg='white', font=('Poppins', 12, 'bold'))
        self.entryfsizer.place(relwidth=0.316, relheight=0.068, relx=0.535, rely=0.6268)
        self.entryfsizer.insert(0, self.jawaban.get("fsizer", "Ukuran rata-rata folikel pada ovarium kanan (mm)"))
        self.entryfsizer.bind("<FocusIn>", lambda e: self.entryfsizer.delete(0, "end"))

        # BUTTON
        self.frame10 = Frame(self.mainframe, bg="#7754d0", highlightthickness=0)
        self.frame10.place(relwidth=0.105, relheight=0.12 , relx=0.047 , rely=0.85)
        self.frm10 = ImageTk.PhotoImage(Image.open("D:/PROJECT/Image/Panah Kiri.png"))
        self.arrow_kiri5 = Button(self.frame10, image=self.frm10, command=lambda: self.get5("kiri"), bg="#764ec5", activebackground="#764ec5", borderwidth=0, highlightthickness=0, cursor="hand2")
        self.arrow_kiri5.place(relwidth=1, relheight=1 , relx=0 , rely=0)

        self.frame11 = Frame(self.mainframe, bg="#7754d0", highlightthickness=0)
        self.frame11.place(relwidth=0.105, relheight=0.12 , relx=0.847 , rely=0.85)
        self.frm11 = ImageTk.PhotoImage(Image.open("D:/PROJECT/Image/Panah Kanan.png"))
        self.arrow_kanan5 = Button(self.frame11, image=self.frm11, command=lambda: self.get5("kanan"), borderwidth=0, highlightthickness=0, cursor="hand2")
        self.arrow_kanan5.place(relwidth=1, relheight=1 , relx=0 , rely=0)


    def soal6(self):
        self.clear_frame()

        new_width = 1366
        new_height = 768

        img1 = Image.open("D:/PROJECT/Image/Soal 6.png")
        img1 = img1.resize((new_width, new_height))
        self.img1 = ImageTk.PhotoImage(img1)

        label = Label(self.mainframe, image=self.img1, bg='white')
        label.pack(anchor="center")

        # FORM SOAL
        self.entrybeta1 = Entry(self.mainframe, width=30, fg='pink', border=0, bg='white', font=('Poppins', 15, 'bold'))
        self.entrybeta1.place(relwidth=0.316, relheight=0.068 , relx=0.155 , rely=0.4568)
        self.entrybeta1.insert(0, self.jawaban.get("beta1HCG", "Masukkan I beta-HCG (mIU/mL)"))
        self.entrybeta1.bind("<FocusIn>", lambda e: self.entrybeta1.delete(0, "end"))

        self.entrybeta2 = Entry(self.mainframe, width=30, fg='pink', border=0, bg='white', font=('Poppins', 15, 'bold'))
        self.entrybeta2.place(relwidth=0.316, relheight=0.068 , relx=0.535 , rely=0.4568)
        self.entrybeta2.insert(0, self.jawaban.get("beta2HCG", "Masukkan II beta-HCG (mIU/mL)"))
        self.entrybeta2.bind("<FocusIn>", lambda e: self.entrybeta2.delete(0, "end"))

        self.entryAMH = Entry(self.mainframe, width=30, fg='pink', border=0, bg='white', font=('Poppins', 15, 'bold'))
        self.entryAMH.place(relwidth=0.316, relheight=0.068 , relx=0.345 , rely=0.6268)
        self.entryAMH.insert(0, self.jawaban.get("AMH", 'Jumlah Hormon AMH'))
        self.entryAMH.bind("<FocusIn>", lambda e: self.entryAMH.delete(0, "end"))

        # BUTTON
        self.frame12 = Frame(self.mainframe, bg="#7754d0", highlightthickness=0)
        self.frame12.place(relwidth=0.105, relheight=0.12 , relx=0.047 , rely=0.85)
        self.frm12 = ImageTk.PhotoImage(Image.open("D:/PROJECT/Image/Panah Kiri.png"))
        self.arrow_kiri6 = Button(self.frame12, image=self.frm12, command=lambda: self.get6("kiri"), bg="#764ec5", activebackground="#764ec5", borderwidth=0, highlightthickness=0, cursor="hand2")
        self.arrow_kiri6.place(relwidth=1, relheight=1 , relx=0 , rely=0)

        self.done = Button(self.mainframe, text="DONE", font=('Poppins',25,'bold'), command=lambda: modelprediction(), fg="white", bg="#ca6380", activebackground="#ca6380",borderwidth=0, highlightthickness=0, cursor="hand2")
        self.done.place(relwidth=0.2, relheight=0.08 , relx=0.4 , rely=0.853)


    def get1(self, arrow):
        self.jawaban.update({
            "berat": self.entryberat.get(),
            "tinggi": self.entrytinggi.get(),
            "panggul": self.entrypanggul.get(),
            "pinggang": self.entrypinggang.get()
        })

        if not all(self.jawaban.values()):
            messagebox.showerror("Error", "Mohon lengkapi semua data sebelum melanjutkan.")
            return False

        try:
            self.jawaban["berat"] = float(self.jawaban["berat"].replace(",", "."))
            self.jawaban["tinggi"] = float(self.jawaban["tinggi"].replace(",", "."))
            self.jawaban["panggul"] = float(self.jawaban["panggul"].replace(",", "."))
            self.jawaban["pinggang"] = float(self.jawaban["pinggang"].replace(",", "."))
        except ValueError:
            messagebox.showerror("Error", "Input harus berupa angka!")
            return False

        self.arah = arrow
        if arrow == "kiri":
            self.home()
        elif arrow == "kanan":
            self.soal2()
        return True

    def get2(self, arrow):
        self.jawaban.update({
            "kondisicycle": self.cycle_var.get(),
            "denyutnadi": self.entrydenyut.get(),
            "endometrium": self.entryendometrium.get(),
        })

        if not all(self.jawaban.values()) or self.jawaban["kondisicycle"] == "Pilih Kondisi Cycle":
            messagebox.showerror("Error", "Mohon lengkapi semua data sebelum melanjutkan.")
            return False

        try:
            self.jawaban["denyutnadi"] = float(self.jawaban["denyutnadi"].replace(",", "."))
            self.jawaban["endometrium"] = float(self.jawaban["endometrium"].replace(",", "."))
        except ValueError:
            messagebox.showerror("Error", "Input harus berupa angka!")
            return False

        self.arah = arrow
        if arrow == "kiri":
            self.soal1()
        elif arrow == "kanan":
            self.soal3()
        return True


    def get3(self, arrow):
        self.jawaban.update({
            "gendut": self.gendut_var.get(),
            "rambut": self.rambut_var.get(),
            "kulit": self.kulit_var.get()
        })

        if not all(value != "Pilih Ya/Tidak" for value in self.jawaban.values()):
            messagebox.showerror("Error", "Mohon lengkapi semua data sebelum melanjutkan.")
            return False

        self.arah = arrow
        if arrow == "kiri":
            self.soal2()
        elif arrow == "kanan":
            self.soal4()
        return True


    def get4(self, arrow):
        self.jawaban.update({
            "rontok": self.rontok_var.get(),
            "jerawat": self.jerawat_var.get(),
            "makanan": self.makanan_var.get()
        })

        if not all(value != "Pilih Ya/Tidak" for value in self.jawaban.values()):
            messagebox.showerror("Error", "Mohon lengkapi semua data sebelum melanjutkan.")
            return False

        self.arah = arrow
        if arrow == "kiri":
            self.soal3()
        elif arrow == "kanan":
            self.soal5()
        return True


    def get5(self, arrow):
        self.jawaban.update({
            "folliclel": self.entryfolliclel.get(),
            "follicler": self.entryfollicler.get(),
            "fsizel": self.entryfsizel.get(),
            "fsizer": self.entryfsizer.get()
        })

        if not all(self.jawaban.values()):
            messagebox.showerror("Error", "Mohon lengkapi semua data sebelum melanjutkan.")
            return False

        try:
            self.jawaban["folliclel"] = float(self.jawaban["folliclel"].replace(",", "."))
            self.jawaban["follicler"] = float(self.jawaban["follicler"].replace(",", "."))
            self.jawaban["fsizel"] = float(self.jawaban["fsizel"].replace(",", "."))
            self.jawaban["fsizer"] = float(self.jawaban["fsizer"].replace(",", "."))
        except ValueError:
            messagebox.showerror("Error", "Input harus berupa angka!")
            return False

        self.arah = arrow
        if arrow == "kiri":
            self.soal4()
        elif arrow == "kanan":
            self.soal6()
        return True


    def get6(self, arrow):
        self.jawaban.update({
            "beta1HCG": self.entrybeta1.get(),
            "beta2HCG": self.entrybeta2.get(),
            "AMH": self.entryAMH.get()
        })

        if not all(self.jawaban.values()):
            messagebox.showerror("Error", "Mohon lengkapi semua data sebelum melanjutkan.")
            return False

        try:
            self.jawaban["beta1HCG"] = float(self.jawaban["beta1HCG"].replace(",", "."))
            self.jawaban["beta2HCG"] = float(self.jawaban["beta2HCG"].replace(",", "."))
            self.jawaban["AMH"] = float(self.jawaban["AMH"].replace(",", "."))
        except ValueError:
            messagebox.showerror("Error", "Input harus berupa angka!")
            return False

        self.arah = arrow
        if arrow == "kiri":
            self.soal5()
        return True


    def get_jawaban(self):
        try:
            berat = float(self.jawaban["berat"].replace(",", ".")) if isinstance(self.jawaban["berat"], str) else float(self.jawaban["berat"])
            tinggi = float(self.jawaban["tinggi"].replace(",", ".")) if isinstance(self.jawaban["tinggi"], str) else float(self.jawaban["tinggi"])

            bmi = round(berat / (tinggi / 100) ** 2, 2)
            self.jawaban['BMI'] = bmi
            
            processed_data = {
                "berat": berat,
                "tinggi": tinggi,
                "BMI": float(self.jawaban["BMI"].replace(",", ".")) if isinstance(self.jawaban["BMI"], str) else float(self.jawaban["BMI"]),
                "denyutnadi": float(self.jawaban["denyutnadi"].replace(",", ".")) if isinstance(self.jawaban["denyutnadi"], str) else float(self.jawaban["denyutnadi"]),
                "kondisicycle": 2 if self.jawaban["kondisicycle"] == "Teratur" else 4,
                "beta1HCG": float(self.jawaban["beta1HCG"].replace(",", ".")) if isinstance(self.jawaban["beta1HCG"], str) else float(self.jawaban["beta1HCG"]),
                "beta2HCG": float(self.jawaban["beta2HCG"].replace(",", ".")) if isinstance(self.jawaban["beta2HCG"], str) else float(self.jawaban["beta2HCG"]),
                "panggul": float(self.jawaban["panggul"].replace(",", ".")) if isinstance(self.jawaban["panggul"], str) else float(self.jawaban["panggul"]),
                "pinggang": float(self.jawaban["pinggang"].replace(",", ".")) if isinstance(self.jawaban["pinggang"], str) else float(self.jawaban["pinggang"]),
                "AMH": float(self.jawaban["AMH"].replace(",", ".")) if isinstance(self.jawaban["AMH"], str) else float(self.jawaban["AMH"]),
                "gendut": 1 if self.jawaban["gendut"] == "Ya" else 0,
                "rambut": 1 if self.jawaban["rambut"] == "Ya" else 0,
                "kulit": 1 if self.jawaban["kulit"] == "Ya" else 0,
                "rontok": 1 if self.jawaban["rontok"] == "Ya" else 0,
                "jerawat": 1 if self.jawaban["jerawat"] == "Ya" else 0,
                "makanan": 1 if self.jawaban["makanan"] == "Ya" else 0,
                "folliclel": float(self.jawaban["folliclel"].replace(",", ".")) if isinstance(self.jawaban["folliclel"], str) else float(self.jawaban["folliclel"]),
                "follicler": float(self.jawaban["follicler"].replace(",", ".")) if isinstance(self.jawaban["follicler"], str) else float(self.jawaban["follicler"]),
                "fsizel": float(self.jawaban["fsizel"].replace(",", ".")) if isinstance(self.jawaban["fsizel"], str) else float(self.jawaban["fsizel"]),
                "fsizer": float(self.jawaban["fsizer"].replace(",", ".")) if isinstance(self.jawaban["fsizer"], str) else float(self.jawaban["fsizer"]),
                                "endometrium": float(self.jawaban["endometrium"].replace(",", ".")) if isinstance(self.jawaban["endometrium"], str) else float(self.jawaban["endometrium"])
            }

        except (ValueError, KeyError) as e:
            messagebox.showerror("Error", f"Kesalahan input: {e}")
            return None

        data_for_prediction = [[*processed_data.values()]]

        print("Processed data untuk prediksi:", data_for_prediction)
        return data_for_prediction



    def hasil(self):
        self.clear_frame()

        new_width = 1366
        new_height = 768

        if prediction[0] == 1:
            img = Image.open("D:/PROJECT/Image/Hasil Yes.png")

        else:
            img = Image.open("D:/PROJECT/Image/Hasil No.png")

        img = img.resize((new_width, new_height))
        self.img = ImageTk.PhotoImage(img)

        label = Label(self.mainframe, image=self.img, bg='white')
        label.pack(anchor="center")

        self.frame11 = Frame(self.mainframe, bg="#7754d0", highlightthickness=0)
        self.frame11.place(relwidth=0.095, relheight=0.14 , relx=0.0485 , rely=0.82)
        self.frm11 = ImageTk.PhotoImage(Image.open("D:/PROJECT/Image/Tombol Home.png"))
        self.home2 = Button(self.frame11, image=self.frm11, command=self.home, bg="#764ec5", activebackground="#764ec5", borderwidth=0, highlightthickness=0, cursor="hand2")
        self.home2.place(relwidth=1, relheight=1 , relx=0 , rely=0)

        hasil_text = Text(self.mainframe, wrap="word", bg='white', fg='#ca6380', font=('Poppins', 11, 'bold'), border=0)
        hasil_text.place(relwidth=0.27, relheight=0.575, relx=0.6, rely=0.275)
        
        # Menambahkan semua data ke widget Text
        data_display = (
            f"Berat : {self.jawaban['berat']} kg\n"
            f"Tinggi : {self.jawaban['tinggi']} cm\n"
            f"BMI : {self.jawaban['BMI']:.2f}\n"
            f"Denyut Nadi : {self.jawaban['denyutnadi']} bpm\n"
            f"Kondisi Siklus : {self.jawaban['kondisicycle']}\n"
            f"I Beta HCG : {self.jawaban['beta1HCG']} IU/L\n"
            f"II Beta HCG : {self.jawaban['beta2HCG']} IU/L\n"
            f"Lingkar Panggul : {self.jawaban['panggul']} cm\n"
            f"Lingkar Pinggang : {self.jawaban['pinggang']} cm\n"
            f"Hormon AMH : {self.jawaban['AMH']} ng/mL\n"
            f"Menggemuk : {self.jawaban['gendut']}\n"
            f"Tumbuh Rambut Berlebih : {self.jawaban['rambut']}\n"
            f"Kulit Gelap : {self.jawaban['kulit']}\n"
            f"Rambut Rontok : {self.jawaban['rontok']}\n"
            f"Jerawat : {self.jawaban['jerawat']}\n"
            f"Sering Makan Fastfood : {self.jawaban['makanan']}\n"
            f"Jumlah Folikel (Kiri) : {self.jawaban['folliclel']}\n"
            f"Jumlah Folikel (Kanan) : {self.jawaban['follicler']}\n"
            f"Ukuran Folikel (Kiri) : {self.jawaban['fsizel']} mm\n"
            f"Ukuran Folikel (Kanan) : {self.jawaban['fsizer']} mm\n"
            f"Ukuran Endometrium : {self.jawaban['endometrium']} mm\n"
        )

        hasil_text.insert("1.0", data_display)
        hasil_text.config(state="disabled")


root = Tk()
my_gui = MyFirstGUI(root)
root.mainloop()