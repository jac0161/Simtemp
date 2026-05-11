from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import simtemp


class SimtempApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Simtemp - Contenedor Reefer 40")
        self.root.geometry("1300x850")

        self.input_path: Path | None = None
        self.out_df = None
        self.params = simtemp.ModelParams()
        self.current_figure = None

        self._build_menu()
        self._build_layout()

    def _build_menu(self) -> None:
        menu = tk.Menu(self.root)

        file_menu = tk.Menu(menu, tearoff=0)
        file_menu.add_command(label="Abrir CSV PVsyst...", command=self.open_input_file)
        file_menu.add_command(label="Ejecutar simulacion", command=self.run_simulation)
        file_menu.add_separator()
        file_menu.add_command(label="Exportar graficas...", command=self.export_plots)
        file_menu.add_command(label="Exportar informe PDF...", command=self.export_pdf)
        file_menu.add_separator()
        file_menu.add_command(label="Salir", command=self.root.destroy)

        menu.add_cascade(label="Archivo", menu=file_menu)
        self.root.config(menu=menu)

    def _build_layout(self) -> None:
        container = ttk.Frame(self.root, padding=10)
        container.pack(fill=tk.BOTH, expand=True)

        left = ttk.Frame(container)
        left.pack(side=tk.LEFT, fill=tk.Y)

        right = ttk.Frame(container)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.file_label = ttk.Label(left, text="Sin fichero cargado", wraplength=360)
        self.file_label.pack(anchor="w", pady=(0, 8))

        self._params_frame(left)

        ttk.Button(left, text="Abrir CSV PVsyst", command=self.open_input_file).pack(fill=tk.X, pady=(8, 4))
        ttk.Button(left, text="Ejecutar simulacion", command=self.run_simulation).pack(fill=tk.X, pady=4)
        ttk.Button(left, text="Exportar graficas", command=self.export_plots).pack(fill=tk.X, pady=4)
        ttk.Button(left, text="Exportar informe PDF", command=self.export_pdf).pack(fill=tk.X, pady=(4, 10))

        ttk.Label(left, text="Resumen", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(8, 4))
        self.summary_text = tk.Text(left, width=48, height=30)
        self.summary_text.pack(fill=tk.BOTH, expand=False)

        selector_row = ttk.Frame(right)
        selector_row.pack(fill=tk.X)

        ttk.Label(selector_row, text="Grafica:").pack(side=tk.LEFT)
        self.plot_choice = tk.StringVar(value="Temperaturas anuales")
        self.plot_combo = ttk.Combobox(
            selector_row,
            textvariable=self.plot_choice,
            state="readonly",
            values=[
                "Temperaturas anuales",
                "Histograma anual",
                "Dia mas caliente",
                "Potencias",
            ],
            width=28,
        )
        self.plot_combo.pack(side=tk.LEFT, padx=8)
        self.plot_combo.bind("<<ComboboxSelected>>", lambda _: self.refresh_plot())

        self.canvas_frame = ttk.Frame(right)
        self.canvas_frame.pack(fill=tk.BOTH, expand=True, pady=(8, 0))

    def _params_frame(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="Parametros")
        frame.pack(fill=tk.X)

        self.param_vars = {
            "t_set_c": tk.StringVar(value=str(self.params.t_set_c)),
            "hysteresis_c": tk.StringVar(value=str(self.params.hysteresis_c)),
            "control_substeps_per_hour": tk.StringVar(value=str(self.params.control_substeps_per_hour)),
            "min_on_time_min": tk.StringVar(value=str(self.params.min_on_time_min)),
            "min_off_time_min": tk.StringVar(value=str(self.params.min_off_time_min)),
            "cooling_max_w": tk.StringVar(value=str(self.params.cooling_max_w)),
            "inverter_nominal_power_w": tk.StringVar(value=str(self.params.inverter_nominal_power_w)),
            "ua_w_per_k": tk.StringVar(value=str(self.params.ua_w_per_k)),
            "c_th_j_per_k": tk.StringVar(value="2000000.0"),
            "alpha": tk.StringVar(value=str(self.params.alpha)),
            "solar_shading_factor": tk.StringVar(value=str(self.params.solar_shading_factor)),
            "a_ext_m2": tk.StringVar(value=str(self.params.a_ext_m2)),
            "h_ext_natural_w_m2k": tk.StringVar(value=str(self.params.h_ext_natural_w_m2k)),
            "k_wind_w_m2k_per_ms": tk.StringVar(value=str(self.params.k_wind_w_m2k_per_ms)),
            "inverter_standby_heat_w": tk.StringVar(value=str(self.params.inverter_standby_heat_w)),
            "ventilation_flow_m3h": tk.StringVar(value=str(self.params.ventilation_flow_m3h)),
        }
        self.wind_conv_var = tk.BooleanVar(value=self.params.use_wind_convection)
        self.ventilation_var = tk.BooleanVar(value=self.params.use_ventilation)

        labels = [
            ("Consigna (C)", "t_set_c"),
            ("Histeresis (C)", "hysteresis_c"),
            ("Subpasos control por hora", "control_substeps_per_hour"),
            ("Tiempo minimo ON (min)", "min_on_time_min"),
            ("Tiempo minimo OFF (min)", "min_off_time_min"),
            ("Potencia frio max (W)", "cooling_max_w"),
            ("Potencia inversor nominal (W)", "inverter_nominal_power_w"),
            ("UA aislamiento (W/K)", "ua_w_per_k"),
            ("Capacidad termica Cth (J/K)", "c_th_j_per_k"),
            ("Absortancia alpha", "alpha"),
            ("Factor sombreado solar", "solar_shading_factor"),
            ("Area exterior total (m2)", "a_ext_m2"),
            ("h_ext natural (W/m2K)", "h_ext_natural_w_m2k"),
            ("k_viento (W/m2K per m/s)", "k_wind_w_m2k_per_ms"),
            ("Calor stand-by inversor (W)", "inverter_standby_heat_w"),
            ("Caudal ventilacion (m3/h)", "ventilation_flow_m3h"),
        ]

        for i, (label, key) in enumerate(labels):
            ttk.Label(frame, text=label).grid(row=i, column=0, sticky="w", padx=6, pady=3)
            ttk.Entry(frame, textvariable=self.param_vars[key], width=14).grid(row=i, column=1, sticky="e", padx=6, pady=3)

        n = len(labels)
        ttk.Checkbutton(frame, text="Conveccion viento exterior", variable=self.wind_conv_var).grid(
            row=n, column=0, columnspan=2, sticky="w", padx=6, pady=6
        )
        ttk.Checkbutton(frame, text="Ventilacion activa", variable=self.ventilation_var).grid(
            row=n + 1, column=0, columnspan=2, sticky="w", padx=6, pady=6
        )

    def _read_params_from_ui(self) -> simtemp.ModelParams:
        p = simtemp.ModelParams()
        for k, var in self.param_vars.items():
            value = float(var.get().strip())
            if k == "control_substeps_per_hour":
                setattr(p, k, int(max(1, round(value))))
            else:
                setattr(p, k, value)
        p.use_wind_convection = self.wind_conv_var.get()
        p.use_ventilation = self.ventilation_var.get()
        return p

    def open_input_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Selecciona fichero horario de PVsyst",
            filetypes=[("CSV", "*.csv;*.CSV"), ("Todos", "*.*")],
        )
        if not path:
            return
        self.input_path = Path(path)
        self.file_label.config(text=f"Fichero: {self.input_path}")

    def run_simulation(self) -> None:
        if self.input_path is None:
            messagebox.showwarning("Fichero", "Selecciona primero un fichero CSV de PVsyst.")
            return

        try:
            self.params = self._read_params_from_ui()
            raw = simtemp.load_input_dataframe(self.input_path)
            cmap = simtemp.infer_column_map(raw)
            hourly = simtemp.prepare_hourly_dataframe(raw, cmap)
            self.out_df = simtemp.simulate(hourly, self.params)
            report = simtemp.annual_report(self.out_df, self.params)
            self.summary_text.delete("1.0", tk.END)
            self.summary_text.insert(tk.END, report + "\n")
            self.refresh_plot()
            messagebox.showinfo("Simulacion", "Simulacion completada correctamente.")
        except Exception as exc:
            messagebox.showerror("Error", f"No se pudo ejecutar la simulacion:\n{exc}")

    def _build_selected_figure(self):
        if self.out_df is None:
            return None

        choice = self.plot_choice.get()
        if choice == "Temperaturas anuales":
            return simtemp.create_temperature_overview_figure(self.out_df, self.params)
        if choice == "Histograma anual":
            return simtemp.create_histogram_figure(self.out_df)
        if choice == "Dia mas caliente":
            return simtemp.create_hottest_day_figure(self.out_df)
        return simtemp.create_power_figure(self.out_df)

    def refresh_plot(self) -> None:
        if self.current_figure is not None:
            self.current_figure.clear()

        for child in self.canvas_frame.winfo_children():
            child.destroy()

        fig = self._build_selected_figure()
        if fig is None:
            return

        canvas = FigureCanvasTkAgg(fig, master=self.canvas_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.current_figure = fig

    def export_plots(self) -> None:
        if self.out_df is None:
            messagebox.showwarning("Datos", "Ejecuta primero la simulacion.")
            return

        folder = filedialog.askdirectory(title="Selecciona carpeta de exportacion")
        if not folder:
            return

        try:
            out_dir = Path(folder)
            simtemp.save_plots(self.out_df, out_dir, self.params)
            self.out_df.to_csv(out_dir / "sim_resultados_horarios.csv", index=True)
            messagebox.showinfo("Exportacion", f"Graficas y CSV exportados en:\n{out_dir}")
        except Exception as exc:
            messagebox.showerror("Error", f"No se pudieron exportar las graficas:\n{exc}")

    def export_pdf(self) -> None:
        if self.out_df is None:
            messagebox.showwarning("Datos", "Ejecuta primero la simulacion.")
            return

        file_path = filedialog.asksaveasfilename(
            title="Guardar informe PDF",
            defaultextension=".pdf",
            filetypes=[("PDF", "*.pdf")],
            initialfile="informe_simtemp.pdf",
        )
        if not file_path:
            return

        try:
            simtemp.export_pdf_report(
                Path(file_path),
                self.out_df,
                self.params,
                source_name=str(self.input_path) if self.input_path else "",
            )
            messagebox.showinfo("PDF", f"Informe exportado:\n{file_path}")
        except Exception as exc:
            messagebox.showerror("Error", f"No se pudo generar el PDF:\n{exc}")


def main() -> None:
    root = tk.Tk()
    app = SimtempApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
