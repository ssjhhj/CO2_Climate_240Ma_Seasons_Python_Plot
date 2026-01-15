import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
from cartopy.util import add_cyclic_point
import matplotlib.ticker as mticker
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
import pandas as pd

# === 1. 读取古地理数据 ===
file_paleo = r"C:\Users\dell\Desktop\CESMdata\paleo_240Ma.nc"
ds_paleo = xr.open_dataset(file_paleo)
lat_paleo = ds_paleo['lat'].values
lon_paleo = ds_paleo['lon'].values
landfrac = ds_paleo['LANDFRAC'].isel(simulation=0)

# === 2. 读取高低 CO₂ 温度数据 ===
file_high = r"C:\Users\dell\Desktop\CESMdata\240m_bnca_high_atm_extracted.nc"
file_low  = r"C:\Users\dell\Desktop\CESMdata\240m_bnca_low_atm_extracted.nc"
ds_high = xr.open_dataset(file_high)
ds_low  = xr.open_dataset(file_low)

TS_high = ds_high["TS"]
TS_low  = ds_low["TS"]

lon = ds_high["lon"]
lat = ds_high["lat"]

# === 3. 转换为摄氏度（°C） ===
TS_high_mean = TS_high.mean("time") - 273.15
TS_low_mean  = TS_low.mean("time") - 273.15
TS_diff = (TS_low_mean - TS_high_mean).fillna(0)

# === 4. 添加周期点 ===
TS_high_cyclic, lon_cyclic = add_cyclic_point(TS_high_mean, coord=lon)
TS_low_cyclic, _           = add_cyclic_point(TS_low_mean, coord=lon)
TS_diff_cyclic, _          = add_cyclic_point(TS_diff, coord=lon)

# === 5. 设置温度图色标（自定义颜色） ===
# 自定义渐变色，例如从蓝-黄-红
colors = ["#313695", "#4575b4", "#74add1", "#ffffbf", "#f46d43", "#d73027", "#a50026"]
cmap_temp = LinearSegmentedColormap.from_list("custom_temp", colors)

vmin = np.floor(float(min(TS_high_mean.min(), TS_low_mean.min())))
vmax = np.ceil(float(max(TS_high_mean.max(), TS_low_mean.max())))
temp_levels = np.arange(vmin, vmax + 1, 2)
temp_ticks = temp_levels

TS_diff_min = np.floor(TS_diff.min())
TS_diff_max = np.ceil(TS_diff.max())
diff_levels = np.arange(TS_diff_min, TS_diff_max + 0.8, 0.8)
diff_ticks = diff_levels

# === 6. 读取风速数据 ===
file_path_low = r"C:\Users\dell\Desktop\CESMdata\wind_992hPa_lowCO2.csv"
df_low = pd.read_csv(file_path_low)
file_path_high = r"C:\Users\dell\Desktop\CESMdata\wind_992hPa_highCO2.csv"
df_high = pd.read_csv(file_path_high)

lat_low = df_low['Latitude'].values
lon_low = df_low['Longitude'].values
u_low = df_low['U_low'].values
v_low = df_low['V_low'].values

lat_high = df_high['Latitude'].values
lon_high = df_high['Longitude'].values
u_high = df_high['U_high'].values
v_high = df_high['V_high'].values

lon_low_adjusted = np.where(lon_low > 180, lon_low - 360, lon_low)
lon_high_adjusted = np.where(lon_high > 180, lon_high - 360, lon_high)

lat_unique = np.unique(lat_low)
lon_unique = np.unique(lon_low_adjusted)
lon_grid, lat_grid = np.meshgrid(lon_unique, lat_unique)

u_grid_low = u_low.reshape(len(lat_unique), len(lon_unique))
v_grid_low = v_low.reshape(len(lat_unique), len(lon_unique))
u_grid_high = u_high.reshape(len(lat_unique), len(lon_unique))
v_grid_high = v_high.reshape(len(lat_unique), len(lon_unique))

u_diff = u_grid_low - u_grid_high
v_diff = v_grid_low - v_grid_high

# === 7. 绘制三张温度与风速结合的子图 ===
fig, axes = plt.subplots(1, 3, figsize=(18, 6), subplot_kw={'projection': ccrs.Robinson()})

# (a) 高CO₂情景
ax1 = axes[0]
im1 = ax1.contourf(lon_cyclic, lat, TS_high_cyclic, levels=temp_levels, cmap=cmap_temp, transform=ccrs.PlateCarree(), extend='both')
ax1.quiver(lon_grid[::2, ::2], lat_grid[::2, ::2], u_grid_low[::2, ::2], v_grid_low[::2, ::2], scale=500, color='black', transform=ccrs.PlateCarree(), zorder=2)
ax1.set_title("(a) High CO₂ scenario")
ax1.contour(lon_paleo, lat_paleo, landfrac, levels=[0.5], colors='black', linewidths=0.5, transform=ccrs.PlateCarree())
grid = ax1.gridlines(draw_labels=True, linewidth=0.5, color='gray', linestyle='--')
grid.xlocator = mticker.MultipleLocator(30)
grid.ylocator = mticker.MultipleLocator(30)

# (b) 低CO₂情景
ax2 = axes[1]
im2 = ax2.contourf(lon_cyclic, lat, TS_low_cyclic, levels=temp_levels, cmap=cmap_temp, transform=ccrs.PlateCarree(), extend='both')
ax2.quiver(lon_grid[::2, ::2], lat_grid[::2, ::2], u_grid_high[::2, ::2], v_grid_high[::2, ::2], scale=500, color='black', transform=ccrs.PlateCarree(), zorder=2)
ax2.set_title("(b) Low CO₂ scenario")
ax2.contour(lon_paleo, lat_paleo, landfrac, levels=[0.5], colors='black', linewidths=0.5, transform=ccrs.PlateCarree())
grid = ax2.gridlines(draw_labels=True, linewidth=0.5, color='gray', linestyle='--')
grid.xlocator = mticker.MultipleLocator(30)
grid.ylocator = mticker.MultipleLocator(30)

# (c) 差值（低 − 高）风速变化
ax3 = axes[2]
im3 = ax3.contourf(lon_cyclic, lat, TS_diff_cyclic, levels=diff_levels, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=TS_diff_min, vcenter=0, vmax=TS_diff_max), transform=ccrs.PlateCarree(), extend='both')
ax3.quiver(lon_grid[::2, ::2], lat_grid[::2, ::2], u_diff[::2, ::2], v_diff[::2, ::2], scale=500, color='green', transform=ccrs.PlateCarree(), zorder=2)
ax3.set_title("(c) Wind Speed Change (Low − High CO₂)")
ax3.contour(lon_paleo, lat_paleo, landfrac, levels=[0.5], colors='black', linewidths=0.5, transform=ccrs.PlateCarree())
grid = ax3.gridlines(draw_labels=True, linewidth=0.5, color='gray', linestyle='--')
grid.xlocator = mticker.MultipleLocator(30)
grid.ylocator = mticker.MultipleLocator(30)

# === 8. 自定义温度色标位置和大小 ===
cbar_ax1 = fig.add_axes([0.15, 0.05, 0.3, 0.02])  # [left, bottom, width, height]
cb1 = fig.colorbar(im1, cax=cbar_ax1, orientation='horizontal', ticks=temp_ticks)
cb1.set_label("Surface Temperature (°C)", fontsize=10)
cb1.ax.tick_params(labelsize=8)

# 温差色标
cbar_ax2 = fig.add_axes([0.57, 0.05, 0.3, 0.02])
cb2 = fig.colorbar(im3, cax=cbar_ax2, orientation='horizontal', ticks=diff_ticks)
cb2.set_label("Δ Temperature (Low − High, °C)", fontsize=10)
cb2.ax.tick_params(labelsize=8)

plt.subplots_adjust(wspace=0.03, bottom=0.15, top=0.95)
plt.tight_layout()
plt.show()