import csv
import json
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont, ImageTk

EXTENSIONES = {".bmp", ".png"}

LOGOS = ["logo-ur.png", "logo-seris.png"]
ALTO_LOGO = 48  
FUENTE_ETIQUETAS = ImageFont.truetype("arial.ttf", 12)
COLUMNAS = [
    "nombreImagen",
    "nombreImagen_numeroGrano",
    "origen",
    "ymin",
    "xmin",
    "ymax",
    "xmax",
    "prediccionModelo",
    "prediccionUsuario",
    "estado",
]
ESPECIES_POLEN = (
    "alnus",
    "alternaria", 
    "artemisa",
    "betula",
    "carex",
    "castaño",
    "chenopodium",
    "cupressus",
    "gramineas",
    "ericacea",
    "pino",
    "platanus",
    "phoenix",
    "populus",
    "quercus",
    "ulmus",
    "urticacea",
    "compuesto",
    "otro",
)


# --------------------------------------------------------------------------
# 1) MODELO
# --------------------------------------------------------------------------
def cargar_modelo():
    """Carga tu modelo YOLO de clasificación una sola vez."""
    ruta_modelo = "C:/Users/ortol/OneDrive/Documentos/Curso 6/TFG Infor/Aplicacion/best_reentrenadoSilverResultStable.pt"
    
    try:
        modelo = YOLO(ruta_modelo)
        return modelo
    except Exception as e:
        print(f"Error al cargar el modelo: {e}")
        return None


def predecir(modelo, ruta_imagen: Path):
    """Devuelve la etiqueta, confianza y detecciones de la imagen."""

    if modelo is None:
        return "Modelo no cargado", None, []

    try:
        results = modelo(str(ruta_imagen), verbose=False)[0]

        boxes = results.boxes
        detecciones = []

        if len(boxes) > 0:
            mejor_idx = int(boxes.conf.argmax())

            clase_id = int(boxes.cls[mejor_idx])
            etiqueta = modelo.names[clase_id]
            confianza = float(boxes.conf[mejor_idx].item())

            coordenadas = boxes.xyxy.cpu().tolist()
            clases = boxes.cls.cpu().tolist()
            confianzas = boxes.conf.cpu().tolist()
            for indice, (xyxy, clase, confianza_caja) in enumerate(
                zip(coordenadas, clases, confianzas)
            ):
                detecciones.append({
                    "indice": indice,
                    "nombre": modelo.names[int(clase)],
                    "confianza": float(confianza_caja),
                    "x1": round(xyxy[0]),
                    "y1": round(xyxy[1]),
                    "x2": round(xyxy[2]),
                    "y2": round(xyxy[3]),
                })

        else:
            etiqueta = "Sin detecciones"
            confianza = None

        return etiqueta, confianza, detecciones

    except Exception as e:
        print(f"Error prediciendo la imagen {ruta_imagen.name}: {e}")
        return "Error de predicción", None, []


# --------------------------------------------------------------------------
# 2) Aplicación
# --------------------------------------------------------------------------
class Revisor(tk.Tk):
    def __init__(self, carpeta: Path, csv_path: Path):
        super().__init__()
        self.title("Herramienta de soporte a la clasificación")
        self.geometry("1100x600")

        self.carpeta = carpeta
        self.csv_path = csv_path
        self.csv_cajas_path = csv_path.with_name(
            f"{csv_path.stem}_cajas.csv"
        )
        self.csv_cajas_eliminadas_path = csv_path.with_name(
            f"{csv_path.stem}_cajas_eliminadas.csv"
        )
        self.csv_cajas_modificadas_path = csv_path.with_name(
            f"{csv_path.stem}_cajas_modificadas.csv"
        )
        self.imagenes = sorted(
            p for p in carpeta.rglob("*") if p.suffix.lower() in EXTENSIONES
        )
        if not self.imagenes:
            messagebox.showerror("Error", "No se encontraron imágenes.")
            self.destroy()
            return

        self.modelo = cargar_modelo()
        self.cache_pred = {}   # ruta relativa -> (etiqueta, confianza, detecciones)
        self.resultados = {}   # clasificación general de imágenes en esta sesión
        self.detecciones_pred_csv = {}  # predicciones originales por imagen
        self.cajas = {}        # ruta relativa -> cajas manuales
        self.cajas_eliminadas = {}  # ruta relativa -> índices de detecciones
        self.cajas_modificadas = {}  # ruta relativa -> cambios por id de detección
        self.cajas_usuario_eliminadas = {}
        self.tamanos_imagenes = {}  # ruta relativa -> (ancho, alto)
        self.clases_yolo = list(ESPECIES_POLEN)
        self._legacy_caja_ids = {}
        self._csv_unificado = False
        self._dibujando_caja = False
        self._eliminando_caja = False
        self._editando_caja = False
        self._inicio_caja = None
        self._rectangulo_temporal = None
        self._inicio_edicion_caja = None
        self._previsualizacion_edicion = None
        self._caja_seleccionada = None
        self._cajas_con_especie_seleccionada = set()
        self.tamano_original = None
        self._cargar_csv()
        self._cargar_cajas()
        self._cargar_cajas_eliminadas()
        self._cargar_cajas_modificadas()

        self.indice = self._primera_pendiente()
        self._foto = None      # referencia para que Tkinter no la libere
        self.zoom = 1.0
        self.imagen_actual = None
        self._construir_ui()
        self.after_idle(self._mostrar)

    # ---------------------------- persistencia ----------------------------
    def _rel(self, ruta: Path) -> str:
        return ruta.relative_to(self.carpeta).as_posix()

    def _cargar_csv(self):
        if self.csv_path.exists():
            with open(self.csv_path, newline="", encoding="utf-8") as f:
                lector = csv.DictReader(f)
                if lector.fieldnames == COLUMNAS:
                    self._csv_unificado = True
                    for fila in lector:
                        rel = fila["nombreImagen"]
                        numero = self._numero_grano(
                            rel, fila["nombreImagen_numeroGrano"]
                        )
                        caja = {
                            "nombre": (
                                fila["prediccionModelo"]
                                or fila["prediccionUsuario"]
                            ),
                            "x1": int(fila["xmin"]),
                            "y1": int(fila["ymin"]),
                            "x2": int(fila["xmax"]),
                            "y2": int(fila["ymax"]),
                            "numero_grano": numero,
                        }
                        if fila["origen"] == "modelo":
                            indice = numero - 1
                            caja_id = f"modelo:{indice}"
                            caja.update({"indice": indice, "caja_id": caja_id})
                            self.detecciones_pred_csv.setdefault(rel, []).append(
                                caja
                            )
                            if fila["estado"] == "eliminada":
                                self.cajas_eliminadas.setdefault(rel, set()).add(
                                    caja_id
                                )
                            elif fila["estado"] == "modificada":
                                self.cajas_modificadas.setdefault(rel, {})[
                                    caja_id
                                ] = {
                                    "nombre": (
                                        fila["prediccionUsuario"]
                                        or caja["nombre"]
                                    ),
                                    "x1": caja["x1"],
                                    "y1": caja["y1"],
                                    "x2": caja["x2"],
                                    "y2": caja["y2"],
                                }
                        elif fila["origen"] == "usuario":
                            if fila["estado"] == "eliminada":
                                self.cajas_usuario_eliminadas.setdefault(
                                    rel, []
                                ).append(caja)
                            else:
                                caja["estado"] = fila["estado"]
                                self.cajas.setdefault(rel, []).append(caja)
                    return

                for fila in lector:
                    rel = fila["imagen"]
                    revision_completada = fila.get("revision_completada")
                    if revision_completada is not None:
                        if revision_completada.lower() == "true":
                            self.resultados[rel] = {
                                "imagen": rel,
                                "correcta": "True",
                                "clasificacion_final": "",
                            }
                    elif fila.get("correcta"):
                        self.resultados[rel] = {
                            "imagen": rel,
                            "correcta": fila["correcta"],
                            "clasificacion_final": fila.get(
                                "clasificacion_final", ""
                            ),
                        }
                    nombre_predicho = (
                        fila.get("grano_predicho") or fila.get("grano")
                    )
                    if fila.get("prediccion") or revision_completada is not None:
                        self.detecciones_pred_csv.setdefault(rel, [])
                    if nombre_predicho:
                        indice = len(self.detecciones_pred_csv.setdefault(rel, []))
                        caja = {
                            "nombre": nombre_predicho,
                            "confianza": fila.get("confianza_grano", ""),
                            "x1": int(fila["x1"]),
                            "y1": int(fila["y1"]),
                            "x2": int(fila["x2"]),
                            "y2": int(fila["y2"]),
                            "indice": indice,
                        }
                        id_anterior = fila.get("caja_id") or json.dumps([
                            caja["nombre"], caja["x1"], caja["y1"],
                            caja["x2"], caja["y2"],
                        ], ensure_ascii=False)
                        caja_id = f"modelo:{indice}"
                        self._legacy_caja_ids.setdefault(rel, {})[
                            id_anterior
                        ] = caja_id
                        caja["caja_id"] = caja_id
                        self.detecciones_pred_csv.setdefault(rel, []).append({
                            **caja,
                            "nombre_corregido": (
                                fila.get("grano_corregido") or ""
                            ),
                        })

    def _cargar_cajas(self):
        if self._csv_unificado:
            return
        if not self.csv_cajas_path.exists():
            return
        with open(self.csv_cajas_path, newline="", encoding="utf-8") as f:
            for fila in csv.DictReader(f):
                rel = fila["imagen"]
                caja = {
                    "nombre": fila["nombre"],
                    "x1": int(fila["x1"]),
                    "y1": int(fila["y1"]),
                    "x2": int(fila["x2"]),
                    "y2": int(fila["y2"]),
                    "estado": "creada",
                }
                caja["numero_grano"] = self._siguiente_numero_grano(rel)
                self.cajas.setdefault(rel, []).append(caja)

    def _guardar_cajas(self):
        self._guardar_csv()

    def _cargar_cajas_eliminadas(self):
        if self._csv_unificado:
            return
        if not self.csv_cajas_eliminadas_path.exists():
            return
        with open(self.csv_cajas_eliminadas_path, newline="", encoding="utf-8") as f:
            for fila in csv.DictReader(f):
                rel = fila["imagen"]
                caja_id = self._legacy_caja_ids.get(rel, {}).get(
                    fila["caja_id"], fila["caja_id"]
                )
                self.cajas_eliminadas.setdefault(rel, set()).add(caja_id)

    def _guardar_cajas_eliminadas(self):
        self._guardar_csv()

    def _cargar_cajas_modificadas(self):
        if self._csv_unificado:
            return
        if not self.csv_cajas_modificadas_path.exists():
            return
        with open(self.csv_cajas_modificadas_path, newline="", encoding="utf-8") as f:
            for fila in csv.DictReader(f):
                rel = fila["imagen"]
                caja_id = self._legacy_caja_ids.get(rel, {}).get(
                    fila["caja_id"], fila["caja_id"]
                )
                self.cajas_modificadas.setdefault(fila["imagen"], {})[
                    caja_id
                ] = {
                    "nombre": fila["nombre"],
                    "x1": int(fila["x1"]),
                    "y1": int(fila["y1"]),
                    "x2": int(fila["x2"]),
                    "y2": int(fila["y2"]),
                }

    def _guardar_cajas_modificadas(self):
        self._guardar_csv()

    @staticmethod
    def _numero_grano(rel, identificador):
        prefijo = f"{rel}_"
        if not identificador.startswith(prefijo):
            raise ValueError(
                f"Identificador de caja no válido para {rel}: {identificador}"
            )
        numero = int(identificador[len(prefijo):])
        if numero < 1:
            raise ValueError(f"Número de grano no válido: {identificador}")
        return numero

    def _siguiente_numero_grano(self, rel):
        numeros = [
            int(deteccion.get("indice", indice)) + 1
            for indice, deteccion in enumerate(
                self.detecciones_pred_csv.get(rel, [])
            )
        ]
        cajas_usuario = (
            self.cajas.get(rel, [])
            + self.cajas_usuario_eliminadas.get(rel, [])
        )
        numeros.extend(
            caja["numero_grano"]
            for caja in cajas_usuario
            if "numero_grano" in caja
        )
        return max(numeros, default=0) + 1

    @staticmethod
    def _id_caja_modelo(deteccion):
        if deteccion.get("caja_id"):
            return deteccion["caja_id"]
        if "indice" in deteccion:
            return f"modelo:{deteccion['indice']}"
        return json.dumps([
            deteccion["nombre"],
            deteccion["x1"],
            deteccion["y1"],
            deteccion["x2"],
            deteccion["y2"],
        ], ensure_ascii=False)

    def _guardar_csv(self):
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNAS)
            w.writeheader()
            for ruta in self.imagenes:  # mantiene el orden del dataset
                rel = self._rel(ruta)
                predicciones = self.detecciones_pred_csv.get(rel, [])
                for indice, deteccion in enumerate(predicciones):
                    caja_id = deteccion.get("caja_id") or self._id_caja_modelo(
                        deteccion
                    )
                    modificacion = self.cajas_modificadas.get(rel, {}).get(
                        caja_id, {}
                    )
                    numero = int(deteccion.get("indice", indice)) + 1
                    caja = {**deteccion, **modificacion}
                    modificada = any(
                        caja[clave] != deteccion[clave]
                        for clave in ("nombre", "x1", "y1", "x2", "y2")
                    )
                    estado = (
                        "eliminada"
                        if caja_id in self.cajas_eliminadas.get(rel, set())
                        else "modificada"
                        if modificada
                        else "Correcta"
                    )
                    w.writerow({
                        "nombreImagen": rel,
                        "nombreImagen_numeroGrano": f"{rel}_{numero}",
                        "origen": "modelo",
                        "ymin": caja["y1"],
                        "xmin": caja["x1"],
                        "ymax": caja["y2"],
                        "xmax": caja["x2"],
                        "prediccionModelo": deteccion["nombre"],
                        "prediccionUsuario": (
                            modificacion.get("nombre", "")
                            if modificacion.get("nombre") != deteccion["nombre"]
                            else ""
                        ),
                        "estado": estado,
                    })
                cajas_usuario = [
                    (caja, caja.get("estado", "creada"))
                    for caja in self.cajas.get(rel, [])
                ] + [
                    (caja, "eliminada")
                    for caja in self.cajas_usuario_eliminadas.get(rel, [])
                ]
                for caja, estado in sorted(
                    cajas_usuario,
                    key=lambda elemento: elemento[0]["numero_grano"],
                ):
                    numero = caja["numero_grano"]
                    w.writerow({
                        "nombreImagen": rel,
                        "nombreImagen_numeroGrano": f"{rel}_{numero}",
                        "origen": "usuario",
                        "ymin": caja["y1"],
                        "xmin": caja["x1"],
                        "ymax": caja["y2"],
                        "xmax": caja["x2"],
                        "prediccionModelo": "",
                        "prediccionUsuario": caja["nombre"],
                        "estado": estado,
                    })

        # Exportar anotaciones en formato YOLO junto a cada imagen
        self._guardar_yolo()

    def _obtener_tamano_imagen(self, ruta: Path, rel: str) -> tuple[int, int]:
        if rel not in self.tamanos_imagenes:
            with Image.open(ruta) as img:
                self.tamanos_imagenes[rel] = img.size
        return self.tamanos_imagenes[rel]

    def _obtener_id_clase_yolo(self, nombre_especie: str) -> int:
        nombre = nombre_especie.strip()
        if nombre not in self.clases_yolo:
            self.clases_yolo.append(nombre)
        return self.clases_yolo.index(nombre)

    def _guardar_yolo(self):
        """Genera un archivo .txt en formato YOLO en la misma carpeta de cada imagen."""
        for ruta in self.imagenes:
            rel = self._rel(ruta)
            tiene_predicciones = rel in self.detecciones_pred_csv
            tiene_cajas_usuario = bool(
                self.cajas.get(rel) or self.cajas_usuario_eliminadas.get(rel)
            )

            # Solo generar .txt para imágenes que ya han sido evaluadas o anotadas
            if not tiene_predicciones and not tiene_cajas_usuario:
                continue

            ancho_img, alto_img = self._obtener_tamano_imagen(ruta, rel)
            if ancho_img <= 0 or alto_img <= 0:
                continue

            lineas_yolo = []
            eliminadas = self.cajas_eliminadas.get(rel, set())

            # 1. Cajas procedentes del modelo (originales o modificadas, nunca eliminadas)
            for deteccion in self.detecciones_pred_csv.get(rel, []):
                caja_id = deteccion.get("caja_id") or self._id_caja_modelo(deteccion)
                if caja_id in eliminadas:
                    continue

                modificacion = self.cajas_modificadas.get(rel, {}).get(caja_id, {})
                caja = {**deteccion, **modificacion}

                especie_final = (
                    modificacion.get("nombre")
                    if modificacion.get("nombre")
                    else deteccion["nombre"]
                )
                class_id = self._obtener_id_clase_yolo(especie_final)
                lineas_yolo.append(
                    self._formatear_linea_yolo(
                        class_id, caja["x1"], caja["y1"], caja["x2"], caja["y2"],
                        ancho_img, alto_img
                    )
                )

            # 2. Cajas creadas o modificadas manualmente por el usuario (activas)
            for caja in self.cajas.get(rel, []):
                if caja.get("estado") == "eliminada":
                    continue
                class_id = self._obtener_id_clase_yolo(caja["nombre"])
                lineas_yolo.append(
                    self._formatear_linea_yolo(
                        class_id, caja["x1"], caja["y1"], caja["x2"], caja["y2"],
                        ancho_img, alto_img
                    )
                )

            # Guardar el .txt en la misma carpeta y con el mismo nombre base que la imagen
            txt_path = ruta.with_suffix(".txt")
            with open(txt_path, "w", encoding="utf-8") as f_txt:
                f_txt.write("\n".join(lineas_yolo) + ("\n" if lineas_yolo else ""))

        # Guardar el listado de clases en la carpeta raíz del dataset
        classes_path = self.carpeta / "classes.txt"
        with open(classes_path, "w", encoding="utf-8") as f_cls:
            f_cls.write("\n".join(self.clases_yolo) + "\n")

    @staticmethod
    def _formatear_linea_yolo(
        class_id: int,
        x1: float, y1: float, x2: float, y2: float,
        ancho_img: int, alto_img: int
    ) -> str:
        x1 = max(0.0, min(float(x1), float(ancho_img)))
        y1 = max(0.0, min(float(y1), float(alto_img)))
        x2 = max(0.0, min(float(x2), float(ancho_img)))
        y2 = max(0.0, min(float(y2), float(alto_img)))

        x_center = ((x1 + x2) / 2.0) / ancho_img
        y_center = ((y1 + y2) / 2.0) / alto_img
        width = abs(x2 - x1) / ancho_img
        height = abs(y2 - y1) / alto_img

        return f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"

    def _primera_pendiente(self) -> int:
        for i, ruta in enumerate(self.imagenes):
            if self._rel(ruta) not in self.resultados:
                return i
        return 0

    # -------------------------------- UI ----------------------------------
    def _construir_ui(self):
        self.columnconfigure(0, weight=12) #Ancho de columna de la imagen
        self.columnconfigure(1, weight=2) #Ancho de columna de la clasificación
        self.rowconfigure(0, weight=1)

        # Izquierda: imagen
        marco_img = ttk.Frame(self, padding=(5,5,0,5))
        marco_img.grid(row=0, column=0, sticky="nsew")
        marco_img.rowconfigure(0, weight=1)
        marco_img.columnconfigure(0, weight=1)
        self.canvas_imagen = tk.Canvas(
            marco_img,
            background=self.cget("background"),
            highlightthickness=0,
            xscrollincrement=30,
            yscrollincrement=30,
        )
        self.canvas_imagen.grid(row=0, column=0, sticky="nsew")
        barra_vertical = ttk.Scrollbar(
            marco_img, orient="vertical", command=self.canvas_imagen.yview
        )
        barra_vertical.grid(row=0, column=1, sticky="ns")
        barra_horizontal = ttk.Scrollbar(
            marco_img, orient="horizontal", command=self.canvas_imagen.xview
        )
        barra_horizontal.grid(row=1, column=0, sticky="ew")
        self.canvas_imagen.configure(
            xscrollcommand=barra_horizontal.set,
            yscrollcommand=barra_vertical.set,
        )
        self._alto_max_canvas = None
        self._imagen_canvas = None
        self.canvas_imagen.bind("<Configure>", self._registrar_alto_maximo_canvas)
        self.canvas_imagen.bind("<ButtonPress-1>", self._iniciar_caja)
        self.canvas_imagen.bind("<B1-Motion>", self._actualizar_caja_temporal)
        self.canvas_imagen.bind("<ButtonRelease-1>", self._finalizar_caja)
        self.canvas_imagen.bind("<MouseWheel>", self._desplazar_vertical)
        self.canvas_imagen.bind(
            "<Shift-MouseWheel>", self._desplazar_horizontal
        )

        # Controles de zoom
        marco_zoom = ttk.Frame(marco_img)
        marco_zoom.grid(row=2, column=0, columnspan=2)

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
        self.lbl_nombre.grid(row=3, column=0, columnspan=2, pady=(8, 0))
        self.lbl_fecha = ttk.Label(marco_img, anchor="center")
        self.lbl_fecha.grid(row=4, column=0, columnspan=2, pady=(2, 0))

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

        # Botones para editar cajas
        botones_cajas = ttk.Frame(marco)
        botones_cajas.grid(row=1, column=0, sticky="ew", pady=(10, 2))

        self.btn_caja = ttk.Button(
            botones_cajas,
            text="Nueva caja (N)",
            command=self._alternar_dibujo_caja,
            width=20
        )
        self.btn_caja.grid(row=2, column=0, sticky="ew", pady=(5, 5))

        self.btn_eliminar_caja = ttk.Button(
            botones_cajas,
            text="Eliminar caja (E)",
            command=self._alternar_eliminar_caja,
            width=20
        )
        self.btn_eliminar_caja.grid(row=4, column=0, sticky="ew", padx=5, pady=(5, 5))

        self.btn_modificar_caja = ttk.Button(
            botones_cajas,
            text="Modificar caja (M)",
            command=self._alternar_edicion_caja,
            width=20
        )
        self.btn_modificar_caja.grid(row=6, column=0, sticky="ew", padx=(5, 0), pady=(5, 5))

        self.lbl_estado = ttk.Label(marco, foreground="gray")
        self.lbl_estado.grid(row=7, column=0, sticky="w", pady=(5, 5))

        # Botones para avanzar y retroceder en las imágenes
        nav = ttk.Frame(marco)
        nav.grid(row=8, column=0, sticky="ew", pady=(40, 0))
        nav.columnconfigure((0, 1), weight=1)
        ttk.Button(nav, text="← Anterior", command=self.anterior).grid(row=0, column=0, sticky="ew", padx=(0, 5))
        ttk.Button(nav, text="Siguiente →", command=self.siguiente).grid(row=0, column=1, sticky="ew", padx=(5, 0))

        # Atajos (se ignoran mientras se escribe en el campo de texto)
        self.bind("<Key-n>", lambda e: self._atajo(self._alternar_dibujo_caja))
        self.bind("<Key-N>", lambda e: self._atajo(self._alternar_dibujo_caja))
        self.bind("<Key-e>", lambda e: self._atajo(self._alternar_eliminar_caja))
        self.bind("<Key-E>", lambda e: self._atajo(self._alternar_eliminar_caja))
        self.bind("<Key-m>", lambda e: self._atajo(self._alternar_edicion_caja))
        self.bind("<Key-M>", lambda e: self._atajo(self._alternar_edicion_caja))
        self.bind("<Left>", lambda e: self._atajo(self.anterior))
        self.bind("<Right>", lambda e: self._atajo(self.siguiente))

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
        if not hasattr(self, "entry") or self.focus_get() is not self.entry:
            accion()

    # ------------------------------ zoom ---------------------------------
    def ampliar(self):
        self.zoom = min(self.zoom * 1.25, 10.0)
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

        img = self.imagen_actual.copy()
        dibujo = ImageDraw.Draw(img)
        rel = self._rel(self.imagenes[self.indice])
        ancho_original, alto_original = self.tamano_original
        escala_x = img.width / ancho_original
        escala_y = img.height / alto_original

        detecciones = self.cache_pred[rel][2]
        eliminadas = self.cajas_eliminadas.get(rel, set())
        for deteccion in detecciones:
            caja_id = self._id_caja_modelo(deteccion)
            deteccion["caja_id"] = caja_id
            coordenadas_editadas = self._previsualizacion_edicion
            if (
                coordenadas_editadas is not None
                and coordenadas_editadas["caja"] is deteccion
            ):
                coordenadas = coordenadas_editadas["coordenadas"]
            else:
                coordenadas = tuple(
                    deteccion[clave] for clave in ("x1", "y1", "x2", "y2")
                )
            color = (
                "orange"
                if self._editando_caja
                and self._caja_seleccionada == ("modelo", caja_id)
                else "blue"
            )
            if self._id_caja_modelo(deteccion) in eliminadas:
                continue
            coordenadas = (
                round(coordenadas[0] * escala_x),
                round(coordenadas[1] * escala_y),
                round(coordenadas[2] * escala_x),
                round(coordenadas[3] * escala_y),
            )
            dibujo.rectangle(coordenadas, outline=color, width=2)
            dibujo.text(
                (coordenadas[0] + 2, max(0, coordenadas[1] - 14)),
                f'{deteccion["nombre"]} {deteccion["confianza"]:.0%}',
                fill=color,
                font=FUENTE_ETIQUETAS,
                stroke_width=2,
                stroke_fill="white",
            )
            if self._editando_caja and self._caja_seleccionada == (
                "modelo", caja_id
            ):
                self._dibujar_manejadores(dibujo, coordenadas, color)

        for caja in self.cajas.get(rel, []):
            coordenadas_originales = tuple(
                caja[clave] for clave in ("x1", "y1", "x2", "y2")
            )
            if (
                self._previsualizacion_edicion is not None
                and self._previsualizacion_edicion["caja"] is caja
            ):
                coordenadas_originales = self._previsualizacion_edicion[
                    "coordenadas"
                ]
            coordenadas = tuple(
                round(valor * escala)
                for valor, escala in zip(
                    coordenadas_originales,
                    (escala_x, escala_y, escala_x, escala_y),
                )
            )
            seleccionado = (
                self._editando_caja
                and self._caja_seleccionada == ("manual", id(caja))
            )
            color = "orange" if seleccionado else "red"
            dibujo.rectangle(coordenadas, outline=color, width=2)
            dibujo.text(
                (coordenadas[0] + 2, max(0, coordenadas[1] - 14)),
                caja["nombre"],
                fill=color,
                font=FUENTE_ETIQUETAS,
                stroke_width=2,
                stroke_fill="white",
            )
            if seleccionado:
                self._dibujar_manejadores(dibujo, coordenadas, color)

        if self._rectangulo_temporal is not None:
            dibujo.rectangle(self._rectangulo_temporal, outline="yellow", width=2)

        ancho = max(1, int(img.width * self.zoom))
        alto = max(1, int(img.height * self.zoom))

        img = img.resize(
            (ancho, alto),
            Image.Resampling.LANCZOS
        )

        if self._alto_max_canvas is not None:
            self.canvas_imagen.configure(
                height=min(alto, self._alto_max_canvas)
            )

        self._foto = ImageTk.PhotoImage(img, master=self)
        if self._imagen_canvas is None:
            self._imagen_canvas = self.canvas_imagen.create_image(
                0, 0, anchor="nw", image=self._foto
            )
        else:
            self.canvas_imagen.itemconfigure(
                self._imagen_canvas, image=self._foto
            )
        self.canvas_imagen.configure(scrollregion=(0, 0, ancho, alto))

    def _dibujar_manejadores(self, dibujo, coordenadas, color):
        radio = 5 / self.zoom
        x1, y1, x2, y2 = coordenadas
        for x, y in (
            (x1, y1), ((x1 + x2) / 2, y1), (x2, y1),
            (x1, (y1 + y2) / 2), (x2, (y1 + y2) / 2),
            (x1, y2), ((x1 + x2) / 2, y2), (x2, y2),
        ):
            dibujo.ellipse(
                (x - radio, y - radio, x + radio, y + radio),
                fill=color,
                outline="white",
            )

    def _registrar_alto_maximo_canvas(self, evento):
        if evento.height <= 10:
            return
        if self._alto_max_canvas is None:
            self._alto_max_canvas = evento.height
            self.after_idle(self._fijar_alto_canvas)

    def _fijar_alto_canvas(self):
        self.canvas_imagen.master.rowconfigure(0, weight=0)
        self._actualizar_zoom()

    def _alternar_dibujo_caja(self):
        self._dibujando_caja = not self._dibujando_caja
        if self._dibujando_caja:
            self._eliminando_caja = False
            self._editando_caja = False
            self._inicio_edicion_caja = None
            self._previsualizacion_edicion = None
            self._caja_seleccionada = None
        self._actualizar_estado_cajas()
        self._inicio_caja = None
        self._rectangulo_temporal = None
        self._actualizar_zoom()

    def _alternar_eliminar_caja(self):
        self._eliminando_caja = not self._eliminando_caja
        if self._eliminando_caja:
            self._dibujando_caja = False
            self._editando_caja = False
            self._inicio_edicion_caja = None
            self._previsualizacion_edicion = None
            self._caja_seleccionada = None
        self._actualizar_estado_cajas()
        self._inicio_caja = None
        self._rectangulo_temporal = None
        self._actualizar_zoom()

    def _alternar_edicion_caja(self):
        self._editando_caja = not self._editando_caja
        self._cajas_con_especie_seleccionada.clear()
        if self._editando_caja:
            self._dibujando_caja = False
            self._eliminando_caja = False
        self._actualizar_estado_cajas()
        self._inicio_caja = None
        self._rectangulo_temporal = None
        self._inicio_edicion_caja = None
        self._previsualizacion_edicion = None
        self._caja_seleccionada = None
        self._actualizar_zoom()

    def _actualizar_estado_cajas(self):
        self.btn_caja.configure(
            text="Cancelar dibujo" if self._dibujando_caja else "Nueva caja (N)"
        )
        self.btn_eliminar_caja.configure(
            text="Cancelar eliminación"
            if self._eliminando_caja else "Eliminar caja (E)"
        )
        self.btn_modificar_caja.configure(
            text="Cancelar modificación"
            if self._editando_caja else "Modificar caja (M)"
        )
        self.lbl_estado.configure(
            text="Arrastra sobre la imagen para dibujar la caja."
            if self._dibujando_caja else
            "Haz clic en una caja del modelo o manual para eliminarla."
            if self._eliminando_caja else
            "Arrastra una caja para moverla o sus bordes para redimensionarla; "
            "haz clic para cambiar su clase."
            if self._editando_caja else ""
        )

    def _coordenada_imagen(self, evento):
        x = self.canvas_imagen.canvasx(evento.x) / self.zoom
        y = self.canvas_imagen.canvasy(evento.y) / self.zoom
        return (
            min(max(x, 0), self.imagen_actual.width),
            min(max(y, 0), self.imagen_actual.height),
        )

    def _desplazar_vertical(self, evento):
        self.canvas_imagen.yview_scroll(int(-evento.delta / 120), "units")

    def _desplazar_horizontal(self, evento):
        self.canvas_imagen.xview_scroll(int(-evento.delta / 120), "units")

    def _iniciar_caja(self, evento):
        if self._eliminando_caja:
            self._eliminar_caja_en(evento)
            return
        if self._editando_caja:
            self._iniciar_edicion_caja(evento)
            return
        if not self._dibujando_caja or self.imagen_actual is None:
            return
        self._inicio_caja = self._coordenada_imagen(evento)
        self._rectangulo_temporal = None

    def _actualizar_caja_temporal(self, evento):
        if self._editando_caja:
            self._actualizar_edicion_caja(evento)
            return
        if self._inicio_caja is None:
            return
        x, y = self._coordenada_imagen(evento)
        x_inicio, y_inicio = self._inicio_caja
        self._rectangulo_temporal = (
            round(min(x_inicio, x)),
            round(min(y_inicio, y)),
            round(max(x_inicio, x)),
            round(max(y_inicio, y)),
        )
        self._actualizar_zoom()

    def _eliminar_caja_en(self, evento):
        if self.imagen_actual is None:
            return
        x, y = self._coordenada_imagen(evento)
        ancho_original, alto_original = self.tamano_original
        x_original = x * ancho_original / self.imagen_actual.width
        y_original = y * alto_original / self.imagen_actual.height
        rel = self._rel(self.imagenes[self.indice])
        detecciones = self.cache_pred[rel][2]
        eliminadas = self.cajas_eliminadas.setdefault(rel, set())
        candidatas = []
        for deteccion in detecciones:
            if (
                self._id_caja_modelo(deteccion) not in eliminadas
                and deteccion["x1"] <= x_original <= deteccion["x2"]
                and deteccion["y1"] <= y_original <= deteccion["y2"]
            ):
                area = (
                    (deteccion["x2"] - deteccion["x1"])
                    * (deteccion["y2"] - deteccion["y1"])
                )
                candidatas.append((area, 1, "modelo", deteccion))
        cajas_manuales = self.cajas.get(rel, [])
        for caja_manual in cajas_manuales:
            if (
                caja_manual["x1"] <= x_original <= caja_manual["x2"]
                and caja_manual["y1"] <= y_original <= caja_manual["y2"]
            ):
                area = (
                    (caja_manual["x2"] - caja_manual["x1"])
                    * (caja_manual["y2"] - caja_manual["y1"])
                )
                candidatas.append((area, 0, "manual", caja_manual))
        if not candidatas:
            self.lbl_estado.configure(
                text="No hay ninguna caja en ese punto."
            )
            return

        _, _, tipo, caja = min(candidatas, key=lambda candidata: candidata[:2])
        if tipo == "modelo":
            caja_id = self._id_caja_modelo(caja)
            eliminadas.add(caja_id)
            ruta_guardado = self.csv_path
            guardar = self._guardar_cajas_eliminadas
            revertir = lambda: eliminadas.remove(caja_id)
        else:
            indice_caja = cajas_manuales.index(caja)
            caja_eliminada = cajas_manuales.pop(indice_caja)
            eliminadas_usuario = self.cajas_usuario_eliminadas.setdefault(
                rel, []
            )
            eliminadas_usuario.append(caja_eliminada.copy())
            ruta_guardado = self.csv_path
            guardar = self._guardar_cajas

            def revertir():
                eliminadas_usuario.pop()
                cajas_manuales.insert(indice_caja, caja_eliminada)

        try:
            guardar()
        except OSError as error:
            revertir()
            messagebox.showerror(
                "Error al guardar",
                f"No se pudo guardar la eliminación en {ruta_guardado}:\n{error}",
                parent=self,
            )
            return
        try:
            etiqueta, _, _ = self.cache_pred[rel]
            self._registrar(False, etiqueta)
            self._bloquear_correccion()
        except OSError as error:
            messagebox.showerror(
                "Error al guardar",
                f"No se pudo guardar la clasificación en {self.csv_path}:\n{error}",
                parent=self,
            )
        self.lbl_estado.configure(text=f"Caja eliminada: {caja['nombre']}")
        self._actualizar_zoom()

    def _finalizar_caja(self, evento):
        if self._editando_caja:
            self._finalizar_edicion_caja(evento)
            return
        if self._inicio_caja is None:
            return
        x, y = self._coordenada_imagen(evento)
        x_inicio, y_inicio = self._inicio_caja
        self._inicio_caja = None
        self._rectangulo_temporal = None
        x1, x2 = sorted((x_inicio, x))
        y1, y2 = sorted((y_inicio, y))
        if x2 - x1 < 2 or y2 - y1 < 2:
            self._actualizar_zoom()
            return
        nombre = self._seleccionar_especie("Nueva caja")
        if nombre is None:
            self._actualizar_zoom()
            return

        ancho_original, alto_original = self.tamano_original
        caja = {
            "nombre": nombre,
            "x1": round(x1 * ancho_original / self.imagen_actual.width),
            "y1": round(y1 * alto_original / self.imagen_actual.height),
            "x2": round(x2 * ancho_original / self.imagen_actual.width),
            "y2": round(y2 * alto_original / self.imagen_actual.height),
            "estado": "creada",
            "numero_grano": self._siguiente_numero_grano(
                self._rel(self.imagenes[self.indice])
            ),
        }
        rel = self._rel(self.imagenes[self.indice])
        self.cajas.setdefault(rel, []).append(caja)
        try:
            self._guardar_cajas()
            etiqueta, _, _ = self.cache_pred[rel]
            self._registrar(False, etiqueta)
            self._bloquear_correccion()
        except OSError as error:
            self.cajas[rel].pop()
            messagebox.showerror(
                "Error al guardar",
                f"No se pudieron guardar las cajas en {self.csv_path}:\n{error}",
                parent=self,
            )
        self._actualizar_zoom()

    def _especies_disponibles(self):
        return list(ESPECIES_POLEN)

    def _seleccionar_especie(self, titulo, inicial=None):
        especies = self._especies_disponibles()
        if not especies:
            messagebox.showerror(
                "Especies no disponibles",
                "No se pudieron obtener las especies del modelo.",
                parent=self,
            )
            return None

        dialogo = tk.Toplevel(self)
        dialogo.title(titulo)
        dialogo.transient(self)
        dialogo.resizable(False, False)
        dialogo.grab_set()

        marco = ttk.Frame(dialogo, padding=12)
        marco.grid(row=0, column=0, sticky="nsew")
        ttk.Label(
            marco, text="Selecciona la especie de polen:"
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))

        opciones = self._especies_disponibles()
        lista = tk.Listbox(
            marco,
            height=min(len(opciones), 12),
            width=max(24, min(max(map(len, opciones)), 48)),
            exportselection=False,
            activestyle="dotbox",
        )
        barra = ttk.Scrollbar(marco, orient="vertical", command=lista.yview)
        lista.configure(yscrollcommand=barra.set)
        lista.grid(row=1, column=0, sticky="nsew")
        barra.grid(row=1, column=1, sticky="ns")
        for especie in opciones:
            lista.insert(tk.END, especie)

        etiqueta_otro = ttk.Label(marco, text="Especifica la especie:")
        entrada_otro = ttk.Entry(marco, width=32)
        etiqueta_otro.grid(row=2, column=0, columnspan=2, sticky="w", pady=(8, 0))
        entrada_otro.grid(row=3, column=0, columnspan=2, sticky="ew")
        etiqueta_otro.grid_remove()
        entrada_otro.grid_remove()

        if inicial in opciones[:-1]:
            indice_inicial = opciones.index(inicial)
            lista.selection_set(indice_inicial)
            lista.see(indice_inicial)
        elif inicial:
            lista.selection_set(len(opciones) - 1)
            entrada_otro.insert(0, inicial)

        def actualizar_otro(_evento=None):
            seleccion = lista.curselection()
            if seleccion and opciones[seleccion[0]] == "otro":
                etiqueta_otro.grid()
                entrada_otro.grid()
                entrada_otro.focus_set()
            else:
                etiqueta_otro.grid_remove()
                entrada_otro.grid_remove()

        actualizar_otro()
        resultado = {"especie": None}

        def aceptar(_evento=None):
            seleccion = lista.curselection()
            if not seleccion:
                messagebox.showwarning(
                    "Selecciona una especie",
                    "Selecciona una especie de la lista.",
                    parent=dialogo,
                )
                return
            especie = opciones[seleccion[0]]
            if especie == "otro":
                especie = entrada_otro.get().strip()
                if not especie:
                    messagebox.showwarning(
                        "Falta la especie",
                        "Escribe el nombre de la especie.",
                        parent=dialogo,
                    )
                    entrada_otro.focus_set()
                    return
            resultado["especie"] = especie
            dialogo.destroy()

        botones = ttk.Frame(marco)
        botones.grid(row=4, column=0, columnspan=2, sticky="e", pady=(10, 0))
        ttk.Button(botones, text="Cancelar", command=dialogo.destroy).pack(
            side="right", padx=(6, 0)
        )
        ttk.Button(botones, text="Aceptar", command=aceptar).pack(side="right")
        lista.bind("<<ListboxSelect>>", actualizar_otro)
        lista.bind("<Double-Button-1>", aceptar)
        dialogo.bind("<Return>", aceptar)
        dialogo.bind("<Escape>", lambda _evento: dialogo.destroy())
        dialogo.protocol("WM_DELETE_WINDOW", dialogo.destroy)
        lista.focus_set()
        self.wait_window(dialogo)
        return resultado["especie"]

    def _seleccionar_caja(self, x, y):
        ancho_original, alto_original = self.tamano_original
        escala_x = self.imagen_actual.width / ancho_original
        escala_y = self.imagen_actual.height / alto_original
        radio = 8 / self.zoom
        rel = self._rel(self.imagenes[self.indice])
        eliminadas = self.cajas_eliminadas.get(rel, set())
        detecciones = self.cache_pred[rel][2]
        manejadores = (
            ("nw", 0, 0), ("n", 0.5, 0), ("ne", 1, 0),
            ("w", 0, 0.5), ("e", 1, 0.5),
            ("sw", 0, 1), ("s", 0.5, 1), ("se", 1, 1),
        )
        candidatas_manejador = []
        candidatas_caja = []
        cajas = [
            ("modelo", deteccion)
            for deteccion in detecciones
            if self._id_caja_modelo(deteccion) not in eliminadas
        ] + [
            ("manual", caja)
            for caja in self.cajas.get(rel, [])
        ]
        for tipo, caja in cajas:
            x1 = caja["x1"] * escala_x
            y1 = caja["y1"] * escala_y
            x2 = caja["x2"] * escala_x
            y2 = caja["y2"] * escala_y
            area = (x2 - x1) * (y2 - y1)
            for manejador, proporcion_x, proporcion_y in manejadores:
                hx = x1 + (x2 - x1) * proporcion_x
                hy = y1 + (y2 - y1) * proporcion_y
                distancia = (hx - x) ** 2 + (hy - y) ** 2
                if distancia <= radio ** 2:
                    candidatas_manejador.append(
                        (distancia, area, tipo, caja, manejador)
                    )
            if x1 <= x <= x2 and y1 <= y <= y2:
                candidatas_caja.append((area, tipo, caja))

        if candidatas_manejador:
            _, _, tipo, caja, manejador = min(
                candidatas_manejador,
                key=lambda candidata: (
                    candidata[0], candidata[1],
                    candidata[2] != "manual",
                ),
            )
            return tipo, caja, manejador
        if candidatas_caja:
            _, tipo, caja = min(
                candidatas_caja,
                key=lambda candidata: (candidata[0], candidata[1] != "manual"),
            )
            return tipo, caja, "mover"
        return None, None, None

    def _iniciar_edicion_caja(self, evento):
        if self.imagen_actual is None:
            return
        x, y = self._coordenada_imagen(evento)
        ancho_original, alto_original = self.tamano_original
        x_original = x * ancho_original / self.imagen_actual.width
        y_original = y * alto_original / self.imagen_actual.height
        tipo, caja, manejador = self._seleccionar_caja(x, y)
        if caja is None:
            self._caja_seleccionada = None
            self.lbl_estado.configure(text="No hay ninguna caja en ese punto.")
            self._actualizar_zoom()
            return

        identificador = (
            self._id_caja_modelo(caja) if tipo == "modelo" else id(caja)
        )
        self._caja_seleccionada = (tipo, identificador)
        self._inicio_edicion_caja = {
            "tipo": tipo,
            "caja": caja,
            "manejador": manejador,
            "x": x_original,
            "y": y_original,
            "coordenadas": tuple(
                caja[clave] for clave in ("x1", "y1", "x2", "y2")
            ),
        }
        self._previsualizacion_edicion = None
        self._actualizar_zoom()

    def _actualizar_edicion_caja(self, evento):
        if self._inicio_edicion_caja is None:
            return
        x, y = self._coordenada_imagen(evento)
        ancho_original, alto_original = self.tamano_original
        x = x * ancho_original / self.imagen_actual.width
        y = y * alto_original / self.imagen_actual.height
        inicio = self._inicio_edicion_caja
        x1, y1, x2, y2 = inicio["coordenadas"]
        manejador = inicio["manejador"]

        if manejador == "mover":
            ancho = x2 - x1
            alto = y2 - y1
            dx = x - inicio["x"]
            dy = y - inicio["y"]
            nuevo_x1 = min(max(x1 + dx, 0), ancho_original - ancho)
            nuevo_y1 = min(max(y1 + dy, 0), alto_original - alto)
            nuevas = (
                round(nuevo_x1), round(nuevo_y1),
                round(nuevo_x1 + ancho), round(nuevo_y1 + alto),
            )
        else:
            if "w" in manejador:
                x1 = min(max(x, 0), x2 - 2)
            elif "e" in manejador:
                x2 = max(min(x, ancho_original), x1 + 2)
            if "n" in manejador:
                y1 = min(max(y, 0), y2 - 2)
            elif "s" in manejador:
                y2 = max(min(y, alto_original), y1 + 2)
            nuevas = tuple(round(valor) for valor in (x1, y1, x2, y2))

        self._previsualizacion_edicion = {
            "caja": inicio["caja"],
            "coordenadas": nuevas,
        }
        self._actualizar_zoom()

    def _finalizar_edicion_caja(self, evento):
        inicio = self._inicio_edicion_caja
        if inicio is None:
            return
        self._actualizar_edicion_caja(evento)
        self._inicio_edicion_caja = None
        previsualizacion = self._previsualizacion_edicion
        self._previsualizacion_edicion = None
        caja = inicio["caja"]
        coordenadas_originales = inicio["coordenadas"]
        coordenadas_nuevas = (
            previsualizacion["coordenadas"]
            if previsualizacion is not None
            else coordenadas_originales
        )
        geometria_modificada = coordenadas_nuevas != coordenadas_originales
        rel = self._rel(self.imagenes[self.indice])
        tipo = inicio["tipo"]
        caja_id = self._id_caja_modelo(caja) if tipo == "modelo" else None
        identificador = caja_id if tipo == "modelo" else id(caja)
        clave_caja = (rel, tipo, identificador)
        if (
            clave_caja in self._cajas_con_especie_seleccionada
            and not geometria_modificada
        ):
            self.lbl_estado.configure(
                text=f"Caja seleccionada: {caja['nombre']}. "
                "Arrastra un borde para cambiar su forma."
            )
            self._actualizar_zoom()
            return

        nombre_original = caja["nombre"]
        if clave_caja in self._cajas_con_especie_seleccionada:
            nombre = nombre_original
        else:
            nombre = self._seleccionar_especie(
                "Modificar caja", nombre_original
            )
            if nombre is None:
                self._actualizar_zoom()
                return

        if not geometria_modificada and nombre == nombre_original:
            self._cajas_con_especie_seleccionada.add(clave_caja)
            self.lbl_estado.configure(
                text=f"Caja seleccionada: {nombre}. "
                "Arrastra un borde para cambiar su forma."
            )
            self._actualizar_zoom()
            return

        caja_anterior = caja.copy()
        modificaciones = self.cajas_modificadas.setdefault(rel, {})
        modificacion_anterior = (
            modificaciones.get(caja_id) if caja_id is not None else None
        )
        for clave, valor in zip(("x1", "y1", "x2", "y2"), coordenadas_nuevas):
            caja[clave] = valor
        caja["nombre"] = nombre
        if tipo == "modelo":
            modificaciones[caja_id] = {
                "nombre": nombre,
                **dict(zip(("x1", "y1", "x2", "y2"), coordenadas_nuevas)),
            }
            guardar = self._guardar_cajas_modificadas
            ruta_guardado = self.csv_path
        else:
            caja["estado"] = "modificada"
            guardar = self._guardar_cajas
            ruta_guardado = self.csv_path
        try:
            guardar()
        except OSError as error:
            if tipo == "modelo":
                if modificacion_anterior is None:
                    modificaciones.pop(caja_id)
                else:
                    modificaciones[caja_id] = modificacion_anterior
            caja.update(caja_anterior)
            messagebox.showerror(
                "Error al guardar",
                f"No se pudo guardar la caja modificada en "
                f"{ruta_guardado}:\n{error}",
                parent=self,
            )
            self._actualizar_zoom()
            return
        self._cajas_con_especie_seleccionada.add(clave_caja)

        try:
            etiqueta, _, _ = self.cache_pred[rel]
            self._registrar(False, etiqueta)
            self._bloquear_correccion()
        except OSError as error:
            messagebox.showerror(
                "Error al guardar",
                f"No se pudo guardar la clasificación en {self.csv_path}:\n{error}",
                parent=self,
            )
        self.lbl_estado.configure(text=f"Caja modificada: {nombre}")
        self._actualizar_zoom()

    # ------------------------------ lógica -------------------------------
    def _mostrar(self):
        if self.imagenes:
            ruta = self.imagenes[self.indice]
            rel = self._rel(ruta)
            self.lbl_nombre.configure(text=rel)
            self.lbl_fecha.configure(text="Fecha: ")
            self.lbl_progreso.configure(
                text=f"Imagen {self.indice + 1} de {len(self.imagenes)}"
            )

        ancho_disponible = self.canvas_imagen.winfo_width()
        alto_disponible = (
            self._alto_max_canvas
            if self._alto_max_canvas is not None
            else (self.canvas_imagen.winfo_height() if self.canvas_imagen.winfo_height() > 1 else 500)
        )
        
        if ancho_disponible <= 1:
            self.after(50, self._mostrar)
            return

        ruta = self.imagenes[self.indice]
        rel = self._rel(ruta)

        # 1. Obtener predicción (con caché)
        prediccion_nueva = rel not in self.cache_pred
        if prediccion_nueva:
            self.cache_pred[rel] = predecir(self.modelo, ruta)

        etiqueta, conf, detecciones = self.cache_pred[rel]
        if prediccion_nueva:
            self.detecciones_pred_csv[rel] = []
            for deteccion in detecciones:
                prediccion_original = dict(deteccion)
                prediccion_original["caja_id"] = self._id_caja_modelo(
                    prediccion_original
                )
                self.detecciones_pred_csv[rel].append(prediccion_original)
            try:
                self._guardar_csv()
            except OSError as error:
                messagebox.showerror(
                    "Error al guardar predicciones",
                    f"No se pudieron guardar las predicciones en "
                    f"{self.csv_path}:\n{error}",
                    parent=self,
                )

        # 2. Mostrar imagen con bounding boxes
        try:
            with Image.open(ruta) as original:
                self.tamano_original = original.size
                self.tamanos_imagenes[rel] = original.size
                img = original.convert("RGB")
            img.thumbnail(
                (ancho_disponible, alto_disponible),
                Image.Resampling.LANCZOS,
            )
            self.imagen_actual = img
            self.zoom = 1.0
            self._inicio_caja = None
            self._rectangulo_temporal = None
            self._inicio_edicion_caja = None
            self._previsualizacion_edicion = None
            self._caja_seleccionada = None
            for deteccion in detecciones:
                caja_id = self._id_caja_modelo(deteccion)
                deteccion["caja_id"] = caja_id
                modificacion = self.cajas_modificadas.get(rel, {}).get(caja_id)
                if modificacion is not None:
                    deteccion.update(modificacion)
            self._actualizar_zoom()
            self.canvas_imagen.xview_moveto(0)
            self.canvas_imagen.yview_moveto(0)

        except Exception as e:
            self._foto = None
            self.canvas_imagen.delete("all")
            self._imagen_canvas = None
            self.canvas_imagen.configure(scrollregion=(0, 0, 0, 0))
            messagebox.showerror(
                "Error al abrir la imagen",
                f"No se pudo abrir la imagen:\n{e}",
                parent=self,
            )

        # 3. Actualizar información de clasificación (si existen los widgets)
        if hasattr(self, "lbl_pred"):
            self.lbl_pred.configure(text=etiqueta)
        if hasattr(self, "lbl_conf"):
            self.lbl_conf.configure(
                text="" if conf is None else f"Confianza: {conf:.1%}"
            )

    def _bloquear_correccion(self):
        if hasattr(self, "var_correccion"):
            self.var_correccion.set("")
        if hasattr(self, "entry"):
            self.entry.configure(state="disabled")
        if hasattr(self, "btn_confirmar"):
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
        if hasattr(self, "entry"):
            self.entry.configure(state="normal")
            self.entry.focus_set()
        if hasattr(self, "btn_confirmar"):
            self.btn_confirmar.configure(state="normal")

    def confirmar_correccion(self):
        if not hasattr(self, "var_correccion"):
            return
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
