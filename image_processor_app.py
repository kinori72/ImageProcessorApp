import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
from tkinterdnd2 import DND_FILES, TkinterDnD
from PIL import Image, ImageTk
import cv2
import numpy as np
import random

def process_grayscale(img):
    if img is None: return None
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img

def process_white_noise(img, k=0.2):
    if img is None: return None
    
    gray = process_grayscale(img.copy())
    
    # T = (1-k)*(1 - p[0]/255) の計算
    T = (1.0 - k) * (1.0 - gray / 255.0)
    
    # P = rand() の計算
    P = np.random.rand(gray.shape[0], gray.shape[1])
    
    # if(P>T){255}else{0} の計算
    result = np.zeros_like(gray)
    result[P > T] = 255
    
    return result

def process_alpha_blending(img1, img2, a=0.5):
    if img1 is None or img2 is None: return None
    
    # 2枚の画像のサイズを合わせる (小さい方に)
    h = min(img1.shape[0], img2.shape[0])
    w = min(img1.shape[1], img2.shape[1])
    img1_resized = img1[:h, :w]
    img2_resized = img2[:h, :w]
    
    return cv2.addWeighted(img1_resized, a, img2_resized, 1.0 - a, 0)

def process_gaussian_filter(img, iterations=1):
    if img is None: return None

    result = img.copy()
    for _ in range(iterations):
        result = cv2.GaussianBlur(result, (5, 5), 0)
    return result

def process_highpass_filter(img, n=1):
    if img is None: return None
    
    low_pass = process_gaussian_filter(img.copy(), iterations=n)
    
    if len(img.shape) == 3 and len(low_pass.shape) == 2:
        low_pass = cv2.cvtColor(low_pass, cv2.COLOR_GRAY2BGR)
    elif len(img.shape) == 2 and len(low_pass.shape) == 3:
        low_pass = cv2.cvtColor(low_pass, cv2.COLOR_BGR2GRAY)

    high_pass = np.clip(img.astype(float) - low_pass.astype(float) + 128, 0, 255)
    return high_pass.astype(np.uint8)

def process_sharpen(img, k=1.5):
    if img is None: return None
    
    # P = p[0] + k*(p[1]-128)
    gray = process_grayscale(img.copy())
    high_pass = process_highpass_filter(gray.copy(), n=1) # CのHG(img2)
    
    # P = gray + k * (high_pass - 128)
    result = gray.astype(float) + k * (high_pass.astype(float) - 128.0)
    result = np.clip(result, 0, 255)
    return result.astype(np.uint8)

def process_hybrid_image(img1, img2):
    if img1 is None or img2 is None: return None

    # GF(img, 5) + HG(img2, 5) - 128
    
    # 2枚の画像をグレー化し、サイズを合わせる
    img1_gray = process_grayscale(img1.copy())
    img2_gray = process_grayscale(img2.copy())
    
    h = min(img1_gray.shape[0], img2_gray.shape[0])
    w = min(img1_gray.shape[1], img2_gray.shape[1])
    img1_resized = img1_gray[:h, :w]
    img2_resized = img2_gray[:h, :w]
    
    # 低周波画像 (ローパス)
    low_pass = process_gaussian_filter(img1_resized, iterations=5)
    
    # 高周波画像 (ハイパス)
    high_pass = process_highpass_filter(img2_resized, n=5)
    
    # P = p[0] + p[1] - 128
    result = low_pass.astype(float) + high_pass.astype(float) - 128.0
    result = np.clip(result, 0, 255)
    return result.astype(np.uint8)

def process_bias_removal(img):
    if img is None: return None
    
    # A + p[1] - 128
    # A = 低周波画像の平均値
    # p[1] = 高周波画像
    
    gray = process_grayscale(img.copy())
    
    # 低周波画像 (GF(img))
    low_pass = process_gaussian_filter(gray.copy(), iterations=1)
    
    # 高周波画像 (HG(img2, 25))
    high_pass = process_highpass_filter(gray.copy(), n=25)
    
    # 平均値 A
    A = np.mean(low_pass)
    
    # P = A + p[1] - 128
    result = A + high_pass.astype(float) - 128.0
    result = np.clip(result, 0, 255)
    return result.astype(np.uint8)

def process_poisson_blending(img1, img2, mask):
    if img1 is None or img2 is None or mask is None: return None

    # 3枚のサイズを、一番小さいものに合わせる
    h = min(img1.shape[0], img2.shape[0], mask.shape[0])
    w = min(img1.shape[1], img2.shape[1], mask.shape[1])
    
    img1_resized = img1[:h, :w] # 貼り付け先 (dst)
    img2_resized = img2[:h, :w] # 切り取り元 (src)
    mask_resized = mask[:h, :w] # マスク

    # マスクを2値化
    mask_gray = process_grayscale(mask_resized)
    _, mask_bin = cv2.threshold(mask_gray, 1, 255, cv2.THRESH_BINARY)
    
    # マスク領域の「中心点」を見つける
    # マスクの白い領域の「重心」を計算して、中心点とする
    M = cv2.moments(mask_bin)
    if M["m00"] == 0:
        # マスクが真っ黒で重心が計算不能の場合、画像の中心を使う
        center = (w // 2, h // 2)
    else:
        # 重心を計算
        center_x = int(M["m10"] / M["m00"])
        center_y = int(M["m01"] / M["m00"])
        center = (center_x, center_y)

    # img2(src) から、mask_bin の領域を切り取り、
    # img1(dst) の center の位置に貼り付け、境界を滑らかに合成する
    try:
        result = cv2.seamlessClone(img2_resized, img1_resized, mask_bin, center, cv2.NORMAL_CLONE)
        return result
    except cv2.error as e:
        messagebox.showerror("エラー", f"ポアソン合成に失敗しました: {e}\n(cv2.seamlessClone)")
        return None

def process_simple_inpainting(img, mask):
    if img is None or mask is None: return None
    
    h = min(img.shape[0], mask.shape[0])
    w = min(img.shape[1], mask.shape[1])
    img_resized = img[:h, :w]
    mask_resized = mask[:h, :w]
    
    mask_gray = process_grayscale(mask_resized)
    _, mask_bin = cv2.threshold(mask_gray, 1, 255, cv2.THRESH_BINARY)
    
    result = cv2.inpaint(img_resized, mask_bin, 3, cv2.INPAINT_TELEA)
    return result

def process_hdr(img1, img2, img3, a=0.8):
    if img1 is None or img2 is None or img3 is None: return None

    # 3枚の画像のサイズを合わせる
    h = min(img1.shape[0], img2.shape[0], img3.shape[0])
    w = min(img1.shape[1], img2.shape[1], img3.shape[1])
    img1_r = img1[:h, :w].astype(float)
    img2_r = img2[:h, :w].astype(float) # 暗
    img3_r = img3[:h, :w].astype(float) # 明

    # Cの p[9]=0.333*p[0]+0.333*p[3]+0.333*p[6];
    avg_img = (img1_r + img2_r + img3_r) / 3.0
    
    # Cの for(n=0; n<9; n++){AFC(img2,3);}
    # AFCは3x3の平均値フィルタ
    avg_blur = avg_img.copy()
    for _ in range(9):
        avg_blur = cv2.blur(avg_blur, (3, 3))
        
    # Cの P[6]=p[0]-p[3]; (p[0]=入力画像, p[3]=平均画像)
    diff = img1_r - avg_blur
    
    # Cの P[15]=p[0]+a*(P[6]);
    result = img1_r + a * diff
    result = np.clip(result, 0, 255)
    return result.astype(np.uint8)

def process_super_resolution(img, c=0.4, s=5):
    if img is None: return None
    
    gray = process_grayscale(img.copy())
    
    expanded = cv2.pyrUp(gray)

    low_pass = process_gaussian_filter(gray, iterations=1)
    laplacian = gray.astype(float) - low_pass.astype(float)

    laplacian_expanded = cv2.pyrUp(laplacian)

    result = expanded.astype(float) + laplacian_expanded * s
    result = np.clip(result, 0, 255)
    return result.astype(np.uint8)

# --- アプリケーション本体 (GUI) ---

class ImageProcessorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("画像処理アプリ")
        self.root.geometry("1200x800")

        # --- 画像を保持する変数 ---
        self.img1 = None # 入力画像1 (OpenCV形式)
        self.img2 = None # 入力画像2 (OpenCV形式)
        self.mask = None # マスク画像 (OpenCV形式)
        self.output_img = None # 出力画像 (OpenCV形式)
        
        # --- Tkinter表示用の画像変数 (参照保持用) ---
        self.tk_img1 = None
        self.tk_img2 = None
        self.tk_mask = None
        self.tk_output = None

        # --- ウィンドウ全体のレイアウト ---
        main_frame = ttk.Frame(root, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # --- 左側：操作パネル ---
        control_panel = ttk.Frame(main_frame, width=300)
        control_panel.pack(side=tk.LEFT, fill=tk.Y, padx=10)

        # --- 右側：画像表示エリア ---
        image_panel = ttk.Frame(main_frame)
        image_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # --- 画像表示エリアのレイアウト (2x2) ---
        img_frame_1 = ttk.LabelFrame(image_panel, text="入力画像 1 (メイン)")
        img_frame_1.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)
        self.lbl_img1 = ttk.Label(img_frame_1, text="画像を読み込むか、ドラッグアンドドロップ")
        self.lbl_img1.pack(fill=tk.BOTH, expand=True)
        # D&D受付
        self.lbl_img1.drop_target_register(DND_FILES)
        self.lbl_img1.dnd_bind('<<Drop>>', lambda e: self.handle_drop(e, 'img1'))

        img_frame_2 = ttk.LabelFrame(image_panel, text="入力画像 2 (合成用)")
        img_frame_2.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)
        self.lbl_img2 = ttk.Label(img_frame_2, text="画像を読み込むか、ドラッグアンドドロップ")
        self.lbl_img2.pack(fill=tk.BOTH, expand=True)
        # D&D受付
        self.lbl_img2.drop_target_register(DND_FILES)
        self.lbl_img2.dnd_bind('<<Drop>>', lambda e: self.handle_drop(e, 'img2'))

        img_frame_3 = ttk.LabelFrame(image_panel, text="マスク画像 (合成用)")
        img_frame_3.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)
        self.lbl_mask = ttk.Label(img_frame_3, text="画像を読み込むか、ドラッグアンドドロップ")
        self.lbl_mask.pack(fill=tk.BOTH, expand=True)
        # D&D受付
        self.lbl_mask.drop_target_register(DND_FILES)
        self.lbl_mask.dnd_bind('<<Drop>>', lambda e: self.handle_drop(e, 'mask'))

        img_frame_4 = ttk.LabelFrame(image_panel, text="出力画像")
        img_frame_4.grid(row=1, column=1, sticky="nsew", padx=5, pady=5)
        self.lbl_output = ttk.Label(img_frame_4, text="処理結果")
        self.lbl_output.pack(fill=tk.BOTH, expand=True)

        image_panel.grid_rowconfigure(0, weight=1)
        image_panel.grid_rowconfigure(1, weight=1)
        image_panel.grid_columnconfigure(0, weight=1)
        image_panel.grid_columnconfigure(1, weight=1)

        # --- 右クリックメニューの作成 ---
        self.output_menu = tk.Menu(self.lbl_output, tearoff=0)
        self.output_menu.add_command(label="画像を保存する", command=self.save_image)
        
        # Windows/Linux は <Button-3>, Mac は <Button-2>
        self.lbl_output.bind("<Button-3>", self.show_output_menu) 
        self.lbl_output.bind("<Button-2>", self.show_output_menu)

        # --- 操作パネル：画像読み込みボタン (ハイブリッド対応) ---
        load_frame = ttk.LabelFrame(control_panel, text="画像読み込み (ボタン)")
        load_frame.pack(fill=tk.X, pady=5)
        
        btn_load1 = ttk.Button(load_frame, text="入力画像 1 を開く", command=lambda: self.load_image_button('img1'))
        btn_load1.pack(fill=tk.X, pady=5)
        btn_load2 = ttk.Button(load_frame, text="入力画像 2 を開く", command=lambda: self.load_image_button('img2'))
        btn_load2.pack(fill=tk.X, pady=5)
        btn_load_mask = ttk.Button(load_frame, text="マスク画像を開く", command=lambda: self.load_image_button('mask'))
        btn_load_mask.pack(fill=tk.X, pady=5)

        # --- 操作パネル：処理ボタン ---
        process_frame = ttk.LabelFrame(control_panel, text="画像処理実行")
        process_frame.pack(fill=tk.X, pady=5)

        buttons = [
            ("αブレンディング", lambda: self.run_processing(process_alpha_blending, 'img1', 'img2')),
            ("ポアソン合成", lambda: self.run_processing(process_poisson_blending, 'img1', 'img2', 'mask')),
            ("ハイブリッドイメージ", lambda: self.run_processing(process_hybrid_image, 'img1', 'img2')),
            ("HDR化", lambda: self.run_processing(process_hdr, 'img1', 'img2', 'mask')),
            ("ホワイトノイズ", lambda: self.run_processing(process_white_noise, 'img1')),
            ("鮮鋭化フィルタ", lambda: self.run_processing(process_sharpen, 'img1')),
            ("バイアス消去", lambda: self.run_processing(process_bias_removal, 'img1')),
            ("高解像度化", lambda: self.run_processing(process_super_resolution, 'img1')),
            ("インペインティング", lambda: self.run_processing(process_simple_inpainting, 'img1', 'mask'))
        ]
        
        for text, command in buttons:
            btn = ttk.Button(process_frame, text=text, command=command)
            btn.pack(fill=tk.X, pady=5)

        # --- 操作パネル：保存・リセット ---
        save_frame = ttk.LabelFrame(control_panel, text="操作")
        save_frame.pack(fill=tk.X, pady=5)
        
        btn_save = ttk.Button(save_frame, text="出力画像を保存", command=self.save_image)
        btn_save.pack(fill=tk.X, pady=5)
        
        btn_reset = ttk.Button(save_frame, text="リセット", command=self.reset_all)
        btn_reset.pack(fill=tk.X, pady=5)

        btn_quit = ttk.Button(control_panel, text="終了する", command=root.quit)
        btn_quit.pack(side=tk.BOTTOM, fill=tk.X, pady=10)

    def load_image_button(self, target_var):
        """(ボタン用) 画像ファイルを開き、パスを取得して読み込み関数に渡す"""
        file_path = filedialog.askopenfilename(
            filetypes=[("Image Files", "*.bmp *.png *.jpg *.jpeg"), ("All Files", "*.*")]
        )
        if not file_path:
            return
        # 読み込み処理を共通関数に任せる
        self.load_image_from_path(file_path, target_var)

    def handle_drop(self, event, target_var):
        """D&Dイベントを処理し、パスを読み込み関数に渡す"""
        file_path = event.data.strip('{}')
        if file_path.startswith('"') and file_path.endswith('"'):
            file_path = file_path[1:-1]
        
        print(f"ドロップされたファイル: {file_path} -> {target_var} へ")
        self.load_image_from_path(file_path, target_var)

    def load_image_from_path(self, file_path, target_var):
        """指定されたパスから画像を読み込み、セットする"""
        if not file_path:
            return
        try:
            # OpenCVで読み込み (日本語パス対応)
            img_stream = open(file_path, "rb")
            img_array = np.asarray(bytearray(img_stream.read()), dtype=np.uint8)
            img_cv = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            img_stream.close()

            if img_cv is None:
                raise ValueError("画像を読み込めません")

            if target_var == 'img1':
                self.img1 = img_cv
                self.display_image(self.img1, self.lbl_img1, 'tk_img1')
            elif target_var == 'img2':
                self.img2 = img_cv
                self.display_image(self.img2, self.lbl_img2, 'tk_img2')
            elif target_var == 'mask':
                self.mask = img_cv
                self.display_image(self.mask, self.lbl_mask, 'tk_mask')

        except Exception as e:
            messagebox.showerror("読み込みエラー", f"ファイルの読み込みに失敗しました:\n{e}")

    def show_output_menu(self, event):
        """出力画像上で右クリックメニューを表示"""
        if self.output_img is not None:
            try:
                self.output_menu.tk_popup(event.x_root, event.y_root)
            finally:
                self.output_menu.grab_release()

    def display_image(self, img_cv, label, tk_var_name):
        """OpenCV画像をTkinterラベルに表示する"""
        if img_cv is None:
            label.config(image='', text="画像を読み込むか、ドラッグアンドドロップ")
            setattr(self, tk_var_name, None)
            return
            
        if len(img_cv.shape) == 3:
            img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_GRAY2RGB)
        
        img_pil = Image.fromarray(img_rgb)
        
        lbl_w = label.winfo_width()
        lbl_h = label.winfo_height()
        
        if lbl_w <= 1 or lbl_h <= 1:
            lbl_w, lbl_h = 400, 300 # デフォルトサイズ
            
        img_pil.thumbnail((lbl_w - 10, lbl_h - 10), Image.Resampling.LANCZOS)
        
        tk_img = ImageTk.PhotoImage(img_pil)
        
        setattr(self, tk_var_name, tk_img) # 参照を保持
        label.config(image=tk_img, text="")

    def run_processing(self, process_func, *args):
        """画像処理を実行し、結果を出力欄に表示する"""
        try:
            inputs = []
            if 'img1' in args:
                if self.img1 is None: raise ValueError("入力画像 1 がありません")
                inputs.append(self.img1.copy())
            if 'img2' in args:
                if self.img2 is None: raise ValueError("入力画像 2 がありません")
                inputs.append(self.img2.copy())
            if 'mask' in args:
                if self.mask is None: raise ValueError("マスク画像がありません")
                inputs.append(self.mask.copy())
            
            # --- 処理実行 ---
            self.output_img = process_func(*inputs)
            # --- 処理実行 ---

            if self.output_img is None:
                raise ValueError("処理が失敗しました (Noneが返されました)")

            self.display_image(self.output_img, self.lbl_output, 'tk_output')
            messagebox.showinfo("成功", f"「{process_func.__name__}」処理が完了しました。")

        except Exception as e:
            messagebox.showerror("処理エラー", f"処理中にエラーが発生しました:\n{e}")

    def save_image(self):
        """出力画像をファイルに保存する"""
        if self.output_img is None:
            messagebox.showwarning("保存エラー", "保存する出力画像がありません。")
            return

        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("JPEG Image", "*.jpg"), ("BMP Image", "*.bmp")]
        )
        if not file_path:
            return

        try:
            is_success, img_buf = cv2.imencode(file_path, self.output_img)
            if not is_success:
                raise ValueError("画像のエンコードに失敗")
            
            with open(file_path, "wb") as f:
                f.write(img_buf)
                
            messagebox.showinfo("保存完了", f"画像を保存しました:\n{file_path}")
        except Exception as e:
            messagebox.showerror("保存エラー", f"ファイルの保存に失敗しました:\n{e}")
            
    def reset_all(self):
        """すべての画像をリセットする"""
        self.img1 = None
        self.img2 = None
        self.mask = None
        self.output_img = None
        
        self.display_image(None, self.lbl_img1, 'tk_img1')
        self.display_image(None, self.lbl_img2, 'tk_img2')
        self.display_image(None, self.lbl_mask, 'tk_mask')
        self.lbl_output.config(image='', text="処理結果 (右クリックで保存可)")
        setattr(self, 'tk_output', None)


# --- アプリケーションの起動 ---
if __name__ == "__main__":
    # D&D対応のために、tk.Tk() ではなく TkinterDND.Tk() を使う
    app_root = TkinterDnD.Tk()
    app = ImageProcessorApp(app_root)
    app_root.mainloop()