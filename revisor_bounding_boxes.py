"""
Herramienta de apoyo a la revisión de clasificación de imágenes.

Uso:
    pip install pillow
    python revisor_clasificacion.py carpeta_imagenes [resultados.csv]

- Izquierda: imagen. Derecha: clasificación del modelo.
- "Correcta" / "Incorrecta". Si es incorrecta se habilita un campo de texto
  para escribir la clase adecuada (Enter para confirmar).
- Los resultados se guardan en CSV tras cada decisión y, al reabrir la
  herramienta, se continúa por la primera imagen sin revisar.

Atajos: C = correcta, I = incorrecta, Enter = confirmar corrección,
        flecha izquierda = imagen anterior, flecha derecha = siguiente.
"""

import csv
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from ultralytics import YOLO
from PIL import Image, ImageTk

EXTENSIONES = {".bmp"}
MAX_ANCHO, MAX_ALTO = 640, 520

LOGOS = ["logo-ur.png", "logo-seris.png"]
ALTO_LOGO = 48  
COLUMNAS = ["imagen", "prediccion", "correcta", "clasificacion_final"]


# --------------------------------------------------------------------------
# 1) MODELO
# --------------------------------------------------------------------------
def cargar_modelo():
    """Carga tu modelo YOLO de clasificación una sola vez."""
    # Reemplaza "yolo26s-cls.pt" o la ruta de tu peso entrenado (ej. "runs/classify/train/weights/best.pt")
    ruta_modelo = "C:/Users/ortol/OneDrive/Documentos/Curso 6/TFG Infor/Aplicacion/best_31.pt"
    
    try:
        modelo = YOLO(ruta_modelo)
        return modelo
    except Exception as e:
        print(f"Error al cargar el modelo: {e}")
        return None


def predecir(modelo, ruta_imagen: Path):
    """Devuelve etiqueta, confianza e imagen con las boxes dibujadas."""

    if modelo is None:
        return "Modelo no cargado", None, None

    try:
        results = modelo(str(ruta_imagen), verbose=False)[0]

        boxes = results.boxes

        if len(boxes) > 0:
            mejor_idx = int(boxes.conf.argmax())

            clase_id = int(boxes.cls[mejor_idx])
            etiqueta = modelo.names[clase_id]
            confianza = float(boxes.conf[mejor_idx].item())

        else:
            etiqueta = "Sin detecciones"
            confianza = None

        # Dibujar las bounding boxes sobre la imagen
        imagen_boxes = results.plot()

        # YOLO devuelve una imagen en formato BGR.
        # PIL necesita RGB.
        imagen_boxes = Image.fromarray(
            imagen_boxes[:, :, ::-1]
        )

        return etiqueta, confianza, imagen_boxes

    except Exception as e:
        print(f"Error prediciendo la imagen {ruta_imagen.name}: {e}")
        return "Error de predicción", None, None


# --------------------------------------------------------------------------
# 2) Aplicación
# --------------------------------------------------------------------------
class Revisor(tk.Tk):
    def __init__(self, carpeta: Path, csv_path: Path):
        super().__init__()
        self.title("Herramienta de soporte a la clasificación")
        self.geometry("1100x640")

        self.carpeta = carpeta
        self.csv_path = csv_path
        self.imagenes = sorted(
            p for p in carpeta.rglob("*") if p.suffix.lower() in EXTENSIONES
        )
        if not self.imagenes:
            messagebox.showerror("Error", "No se encontraron imágenes.")
            self.destroy()
            return

        self.modelo = cargar_modelo()
        self.cache_pred = {}   # ruta relativa -> (etiqueta, confianza)
        self.resultados = {}   # ruta relativa -> dict con COLUMNAS
        self._cargar_csv()

        self.indice = self._primera_pendiente()
        self._foto = None      # referencia para que Tkinter no la libere
        self.zoom = 1.0
        self.imagen_actual = None
        self._construir_ui()
        self._mostrar()

    # ---------------------------- persistencia ----------------------------
    def _rel(self, ruta: Path) -> str:
        return ruta.relative_to(self.carpeta).as_posix()

    def _cargar_csv(self):
        if self.csv_path.exists():
            with open(self.csv_path, newline="", encoding="utf-8") as f:
                for fila in csv.DictReader(f):
                    self.resultados[fila["imagen"]] = fila

    def _guardar_csv(self):
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNAS)
            w.writeheader()
            for ruta in self.imagenes:  # mantiene el orden del dataset
                fila = self.resultados.get(self._rel(ruta))
                if fila:
                    w.writerow(fila)

    def _primera_pendiente(self) -> int:
        for i, ruta in enumerate(self.imagenes):
            if self._rel(ruta) not in self.resultados:
                return i
        return 0

    # -------------------------------- UI ----------------------------------
    def _construir_ui(self):
        self.columnconfigure(0, weight=3)
        self.columnconfigure(1, weight=2)
        self.rowconfigure(0, weight=1)

        # Izquierda: imagen
        marco_img = ttk.Frame(self, padding=10)
        marco_img.grid(row=0, column=0, sticky="nsew")
        marco_img.rowconfigure(0, weight=1)
        marco_img.columnconfigure(0, weight=1)
        self.lbl_imagen = ttk.Label(marco_img, anchor="center")
        self.lbl_imagen.grid(row=0, column=0, sticky="nsew")
        # Controles de zoom
        marco_zoom = ttk.Frame(marco_img)
        marco_zoom.grid(row=1, column=0, pady=10)

        ttk.Button(
            marco_zoom,
            text="＋ Zoom",
            command=self.ampliar
        ).pack(side="left", padx=5)

        ttk.Button(
            marco_zoom,
            text="－ Zoom",
            command=self.reducir
        ).pack(side="left", padx=5)

        ttk.Button(
            marco_zoom,
            text="Restablecer",
            command=self.restablecer_zoom
        ).pack(side="left", padx=5)

        self.lbl_nombre = ttk.Label(marco_img, anchor="center")
        self.lbl_nombre.grid(row=2, column=0, pady=(8, 0))

        # Derecha: clasificación y controles
        marco = ttk.Frame(self, padding=20)
        marco.grid(row=0, column=1, sticky="nsew")
        marco.columnconfigure(0, weight=1)

        # Cabecera: progreso a la izquierda, logos arriba a la derecha
        cabecera = ttk.Frame(marco)
        cabecera.grid(row=0, column=0, sticky="ew")
        self.lbl_progreso = ttk.Label(cabecera, text="Imagen 0 de 0", font=("TkDefaultFont", 10))
        self.lbl_progreso.pack(side="left", anchor="w")

        self._logos = []  # referencias para que Tkinter no libere las imágenes
        marco_logos = ttk.Frame(cabecera)
        marco_logos.pack(side="right", anchor="e")
        for ruta_logo in LOGOS:
            foto = self._cargar_logo(ruta_logo)
            if foto is None:
                continue
            self._logos.append(foto)
            ttk.Label(marco_logos, image=foto).pack(side="left", padx=(10,0))

        ttk.Label(marco, text="Clasificación del modelo:",
                  font=("TkDefaultFont", 11)).grid(row=1, column=0, sticky="w", pady=(25, 0))
        self.lbl_pred = ttk.Label(marco, font=("TkDefaultFont", 22, "bold"),
                                  wraplength=380)
        self.lbl_pred.grid(row=2, column=0, sticky="w", pady=(5, 0))
        self.lbl_conf = ttk.Label(marco)
        self.lbl_conf.grid(row=3, column=0, sticky="w")

        botones = ttk.Frame(marco)
        botones.grid(row=4, column=0, sticky="ew", pady=30)
        botones.columnconfigure((0, 1), weight=1)
        self.btn_ok = ttk.Button(botones, text="✔ Correcta (C)", command=self.marcar_correcta)
        self.btn_ok.grid(row=0, column=0, sticky="ew", padx=(0, 5), ipady=8)
        self.btn_ko = ttk.Button(botones, text="✘ Incorrecta (I)", command=self.marcar_incorrecta)
        self.btn_ko.grid(row=0, column=1, sticky="ew", padx=(5, 0), ipady=8)

        ttk.Label(marco, text="Clasificación adecuada:").grid(row=5, column=0, sticky="w")
        self.var_correccion = tk.StringVar()
        self.entry = ttk.Entry(marco, textvariable=self.var_correccion,
                               font=("TkDefaultFont", 12), state="disabled")
        self.entry.grid(row=6, column=0, sticky="ew", pady=(5, 5))
        self.btn_confirmar = ttk.Button(marco, text="Confirmar corrección (Enter)",
                                        command=self.confirmar_correccion, state="disabled")
        self.btn_confirmar.grid(row=7, column=0, sticky="ew")

        nav = ttk.Frame(marco)
        nav.grid(row=8, column=0, sticky="ew", pady=(40, 0))
        nav.columnconfigure((0, 1), weight=1)
        ttk.Button(nav, text="← Anterior", command=self.anterior).grid(row=0, column=0, sticky="ew", padx=(0, 5))
        ttk.Button(nav, text="Siguiente →", command=self.siguiente).grid(row=0, column=1, sticky="ew", padx=(5, 0))

        self.lbl_estado = ttk.Label(marco, foreground="gray")
        self.lbl_estado.grid(row=9, column=0, sticky="w", pady=(20, 0))

        # Atajos (se ignoran mientras se escribe en el campo de texto)
        self.bind("<Key-c>", lambda e: self._atajo(self.marcar_correcta))
        self.bind("<Key-i>", lambda e: self._atajo(self.marcar_incorrecta))
        self.bind("<Left>", lambda e: self._atajo(self.anterior))
        self.bind("<Right>", lambda e: self._atajo(self.siguiente))
        self.entry.bind("<Return>", lambda e: self.confirmar_correccion())

    def _cargar_logo(self, ruta_logo):
        ruta = Path(ruta_logo)
        if not ruta.is_absolute():
            ruta = Path(__file__).resolve().parent / ruta
        try:
            img = Image.open(ruta).convert("RGBA")
            ancho = max(1, round(img.width * ALTO_LOGO / img.height))
            img = img.resize((ancho, ALTO_LOGO), Image.LANCZOS)
            return ImageTk.PhotoImage(img, master=self)
        except Exception as e:
            print(f"Aviso: no se pudo cargar el logo '{ruta}': {e}")
            return None

    def _atajo(self, accion):
        if self.focus_get() is not self.entry:
            accion()
# ------------------------------ zoom ---------------------------------
    def ampliar(self):
        self.zoom = min(self.zoom * 1.25, 5.0)
        self._actualizar_zoom()


    def reducir(self):
        self.zoom = max(self.zoom / 1.25, 0.2)
        self._actualizar_zoom()


    def restablecer_zoom(self):
        self.zoom = 1.0
        self._actualizar_zoom()


    def _actualizar_zoom(self):

        if self.imagen_actual is None:
            return

        ancho = int(self.imagen_actual.width * self.zoom)
        alto = int(self.imagen_actual.height * self.zoom)

        img = self.imagen_actual.resize(
            (ancho, alto),
            Image.Resampling.LANCZOS
        )

        self._foto = ImageTk.PhotoImage(img, master=self)

        self.lbl_imagen.configure(image=self._foto)
        self.lbl_imagen.image = self._foto

    # ------------------------------ lógica -------------------------------
    
    def _mostrar(self):
        ruta = self.imagenes[self.indice]
        rel = self._rel(ruta)

        # 1. Obtener predicción (con caché)
        if rel not in self.cache_pred:
            self.cache_pred[rel] = predecir(self.modelo, ruta)

        etiqueta, conf, imagen_boxes = self.cache_pred[rel]

        # 2. Mostrar imagen con bounding boxes
        try:
            if imagen_boxes is not None:
                img = imagen_boxes.copy()
            else:
                img = Image.open(ruta).convert("RGB")

            img.thumbnail((MAX_ANCHO, MAX_ALTO))
            self.imagen_actual = img
            self.zoom = 1.0
            self._actualizar_zoom()
            self._foto = ImageTk.PhotoImage(img, master=self)
            self.lbl_imagen.configure(image=self._foto, text="")
            self.lbl_imagen.image = self._foto

        except Exception as e:
            self._foto = None
            self.lbl_imagen.configure(
                image="",
                text=f"No se pudo abrir la imagen:\n{e}"
            )

        # 3. Actualizar información de clasificación
        self.lbl_nombre.configure(text=rel)
        self.lbl_pred.configure(text=etiqueta)

        self.lbl_conf.configure(
            text="" if conf is None else f"Confianza: {conf:.1%}"
        )

        self.lbl_progreso.configure(
            text=f"Imagen {self.indice + 1} de {len(self.imagenes)}"
        )


    def _bloquear_correccion(self):
        self.var_correccion.set("")
        self.entry.configure(state="disabled")
        self.btn_confirmar.configure(state="disabled")

    def _registrar(self, correcta: bool, final: str):
        ruta = self.imagenes[self.indice]
        rel = self._rel(ruta)
        etiqueta, conf, imagen_boxes = self.cache_pred[rel]
        self.resultados[rel] = {
            "imagen": rel,
            "prediccion": etiqueta,
            "correcta": str(correcta),
            "clasificacion_final": final,
        }
        self._guardar_csv()

    def marcar_correcta(self):
        etiqueta, conf, imagen_boxes = self.cache_pred[self._rel(self.imagenes[self.indice])]
        self._registrar(True, etiqueta)
        self.siguiente()

    def marcar_incorrecta(self):
        self.entry.configure(state="normal")
        self.btn_confirmar.configure(state="normal")
        self.entry.focus_set()

    def confirmar_correccion(self):
        nueva = self.var_correccion.get().strip()
        if not nueva:
            messagebox.showwarning("Falta la clasificación",
                                   "Escribe la clasificación adecuada.")
            return
        self._registrar(False, nueva)
        self._bloquear_correccion()
        self.focus_set()
        self.siguiente()

    def siguiente(self):
        if self.indice < len(self.imagenes) - 1:
            self.indice += 1
            self._mostrar()
        else:
            self._mostrar()
            if len(self.resultados) >= len(self.imagenes):
                messagebox.showinfo("Fin", f"Revisión completada.\nResultados en: {self.csv_path}")

    def anterior(self):
        if self.indice > 0:
            self.indice -= 1
            self._mostrar()


def main():
    if len(sys.argv) >= 2:
        carpeta = Path(sys.argv[1])
    else:
        raiz = tk.Tk()
        raiz.withdraw()
        elegida = filedialog.askdirectory(title="Selecciona la carpeta del dataset")
        raiz.destroy()  # destruir la raíz temporal antes de crear la app
        if not elegida:
            return
        carpeta = Path(elegida)

    csv_path = Path(sys.argv[2]) if len(sys.argv) >= 3 else carpeta / "resultados_revision.csv"
    app = Revisor(carpeta, csv_path)
    if app.winfo_exists():
        app.mainloop()


if __name__ == "__main__":
    main()