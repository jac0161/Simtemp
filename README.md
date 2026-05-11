# Simtemp - Contenedor reefer 40' (modelo horario)

Este proyecto estima la temperatura interior de un contenedor marino TEU 40 aislado y refrigerado a consigna de 30 C, con potencia frigorifica maxima de 10 kW.

Supuestos de este modelo:

- Unica fuente de calor interna: inversor
- No hay ventilacion ni infiltracion de aire
- Fuentes externas siempre consideradas: ambiente y radiacion solar
- Se incluye radiacion directa de forma explicita cuando existe columna DNI

## Ecuacion usada

Modelo de 1 nodo termico:

T(k+1) = T(k) + (dt/Cth) * (Q_env + Q_solar + Q_inv + Q_inf - Q_frio)

El programa calcula dos escenarios en paralelo:

- Con equipo de refrigeracion ON/OFF
- Sin equipo de refrigeracion (Q_frio = 0)

Donde:

- Q_inv = P_inv * (1 - eta/100)
- Q_inf = 0 (sin ventilacion/infiltracion)
- Q_solar = Q_solar_directa + Q_solar_difusa
- Q_frio esta limitado a 10,000 W
- Control frigorifico con consigna 30 C e histeresis 2 C:
  - Enciende a T >= 32 C
  - Apaga a T <= 30 C
- Paso temporal: 1 hora

## Columnas esperadas (CSV)

El script intenta detectar columnas automaticamente. Si no lo logra, usa `--columns-json`.

El script ya soporta directamente exportaciones horarias de PVsyst (cabecera larga, `;` como separador y decimal con `,`).

Campos requeridos:

- time: fecha/hora
- t_amb_c: temperatura ambiente (C)
- ghi_w_m2: irradiancia global horizontal (W/m2)
- dni_w_m2: irradiancia directa normal (W/m2) (opcional, recomendada)
- beam_hor_w_m2: irradiancia directa en horizontal (W/m2) (opcional, usada si existe)
- p_inv_w: potencia del inversor (W) (opcional, si no existe se usa potencia nominal)
- eta_inv_pct: rendimiento del inversor (%)

Para tu fichero PVsyst, el mapeo recomendado es:

- time -> `fecha`
- t_amb_c -> `T_Amb`
- ghi_w_m2 -> `GlobHor`
- beam_hor_w_m2 -> `BeamHor`
- p_inv_w -> `E_Grid` (PVsyst suele darlo en kW, el script lo convierte automaticamente a W)
- eta_inv_pct -> `EffInvR`

## Uso rapido

1) Instalar dependencias:

```bash
pip install -r requirements.txt
```

2) Ejecutar:

```bash
python simtemp.py --input datos_pvsyst.csv --output output
```

Para exportar tambien el informe PDF automaticamente:

```bash
python simtemp.py --input datos_pvsyst.csv --output output --pdf-report
```

Interfaz grafica (abrir fichero, simular y exportar):

```bash
python simtemp_gui.py
```

Usar preset de calibracion realista:

```bash
python simtemp.py --input datos_pvsyst.csv --params params_calibracion_base_realista.json --output output --pdf-report
```

Usar preset para verano critico (condicion mas exigente):

```bash
python simtemp.py --input datos_pvsyst.csv --params params_calibracion_verano_critico.json --output output --pdf-report
```

Con potencia nominal del inversor configurable (por defecto 12000 W):

```bash
python simtemp.py --input datos_pvsyst.csv --inverter-power-w 12000 --output output
```

3) Si necesitas mapear columnas manualmente, crea un JSON:

```json
{
  "time": "fecha",
  "t_amb_c": "T_Amb",
  "ghi_w_m2": "GlobHor",
  "beam_hor_w_m2": "BeamHor",
  "p_inv_w": "E_Grid",
  "eta_inv_pct": "EffInvR"
}
```

Y ejecuta:

```bash
python simtemp.py --input datos_pvsyst.csv --columns-json columns_map.json --output output
```

## Parametros opcionales

Puedes pasar un JSON de parametros con `--params` para calibrar el modelo:

```json
{
  "t_set_c": 30.0,
  "cooling_max_w": 10000.0,
  "hysteresis_c": 2.0,
  "ua_w_per_k": 55.0,
  "c_th_j_per_k": 25000000.0,
  "alpha": 0.55,
  "a_solar_m2": 67.0,
  "solar_shading_factor": 0.85,
  "direct_gain_factor": 0.35,
  "diffuse_gain_factor": 0.65,
  "dni_to_horizontal_factor": 0.5,
  "t_init_c": 30.0,
  "inverter_nominal_power_w": 12000.0
}
```

## Salidas

En la carpeta output:

- sim_resultados_horarios.csv
- resumen_anual.txt
- metricas_significativas.txt
- temperaturas.png
- potencias.png
- histograma_temperaturas.png
- dia_mas_caliente.png
- informe_simtemp.pdf (si usas `--pdf-report` o la GUI)

Columnas clave del CSV de salida:

- t_int_with_cooling_c
- t_int_without_cooling_c
- q_cool_w
- compressor_on

El informe PDF incluye:

- resumen anual
- histograma de temperaturas y frecuencias (con y sin refrigeracion)
- perfil horario del dia con mayor temperatura interior
- indicadores de riesgo termico: horas por encima de 45 C y 60 C (con y sin refrigeracion)

## Notas de calibracion

- Ajusta `ua_w_per_k`, `alpha`, `a_solar_m2` y `c_th_j_per_k` con datos reales medidos.
- Si tienes DNI, incluyela para modelar mejor la componente solar directa.
- Si la serie no es horaria, el script remuestrea a 1h e interpola huecos pequenos.

Calibracion por sensibilidad automatica:

```bash
python calibracion_sensibilidad.py --input datos_pvsyst.csv --output output/sensibilidad_calibracion.csv --top 20
```

Archivos de apoyo incluidos:

- params_calibracion_base_realista.json
- params_calibracion_verano_critico.json
- calibracion_sensibilidad.py
