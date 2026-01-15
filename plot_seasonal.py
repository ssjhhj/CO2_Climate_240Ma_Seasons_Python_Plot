import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
from cartopy.util import add_cyclic_point
import matplotlib.ticker as mticker
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
import pandas as pd
from pathlib import Path

# === 1. 读取古地理数据 ===
file_paleo = r"D:\Desktop\XLWD\project\work12\Else\project118--12.23\project118\paleo_240Ma.nc"
ds_paleo = xr.open_dataset(file_paleo)
lat_paleo = ds_paleo['lat'].values
lon_paleo = ds_paleo['lon'].values
landfrac = ds_paleo['LANDFRAC'].isel(simulation=0) if 'simulation' in ds_paleo['LANDFRAC'].dims else ds_paleo['LANDFRAC']

# === 2. 读取高低CO₂ CSV数据 ===
file_high = r"D:\Desktop\XLWD\project\work12\Else\project118--12.23\project118\high_co2_modified_time.csv"
file_low = r"D:\Desktop\XLWD\project\work12\Else\project118--12.23\project118\low_co2_modified_time.csv"

print("正在读取数据...")
df_high = pd.read_csv(file_high)
df_low = pd.read_csv(file_low)

# 提取月份（使用字符串操作，因为1501年超出了pandas datetime范围）
# 时间格式：'1501-02-01 00:00:00'，提取月份部分
df_high['month'] = df_high['time'].str.split('-').str[1].astype(int)
df_low['month'] = df_low['time'].str.split('-').str[1].astype(int)

# 定义季节
# 冬季：12, 1, 2
# 春季：3, 4, 5
# 夏季：6, 7, 8
# 秋季：9, 10, 11
def get_season(month):
    if month in [12, 1, 2]:
        return 'winter'
    elif month in [3, 4, 5]:
        return 'spring'
    elif month in [6, 7, 8]:
        return 'summer'
    elif month in [9, 10, 11]:
        return 'autumn'

df_high['season'] = df_high['month'].apply(get_season)
df_low['season'] = df_low['month'].apply(get_season)

# === 3. 处理数据和创建网格 ===
def process_season_data(df_high_season, df_low_season):
    """处理单个季节的数据，返回网格化的温度和风场数据"""
    # 复制数据框以避免修改原始数据
    df_high_season = df_high_season.copy()
    df_low_season = df_low_season.copy()
    
    # 调整经度范围（如果>180，转换为-180到180）
    df_high_season['lon_adj'] = np.where(df_high_season['lon'] > 180, 
                                          df_high_season['lon'] - 360, 
                                          df_high_season['lon'])
    df_low_season['lon_adj'] = np.where(df_low_season['lon'] > 180, 
                                         df_low_season['lon'] - 360, 
                                         df_low_season['lon'])
    
    # 获取唯一的经纬度（使用调整后的经度）
    lat_unique = np.sort(np.unique(df_high_season['lat'].values))
    lon_unique = np.sort(np.unique(df_high_season['lon_adj'].values))
    
    # 创建网格
    lon_grid, lat_grid = np.meshgrid(lon_unique, lat_unique)
    
    # 计算每个网格点的季节平均值
    # 按经纬度分组求平均
    high_grouped = df_high_season.groupby(['lat', 'lon_adj']).agg({
        'TS': 'mean',
        'U': 'mean',
        'V': 'mean'
    }).reset_index()
    
    low_grouped = df_low_season.groupby(['lat', 'lon_adj']).agg({
        'TS': 'mean',
        'U': 'mean',
        'V': 'mean'
    }).reset_index()
    
    # 创建网格数组
    nlat = len(lat_unique)
    nlon = len(lon_unique)
    
    TS_high_grid = np.full((nlat, nlon), np.nan)
    TS_low_grid = np.full((nlat, nlon), np.nan)
    U_high_grid = np.full((nlat, nlon), np.nan)
    U_low_grid = np.full((nlat, nlon), np.nan)
    V_high_grid = np.full((nlat, nlon), np.nan)
    V_low_grid = np.full((nlat, nlon), np.nan)
    
    # 填充网格数据
    for idx, row in high_grouped.iterrows():
        lat_idx = np.where(lat_unique == row['lat'])[0][0]
        lon_idx = np.where(lon_unique == row['lon_adj'])[0][0]
        TS_high_grid[lat_idx, lon_idx] = row['TS']
        U_high_grid[lat_idx, lon_idx] = row['U']
        V_high_grid[lat_idx, lon_idx] = row['V']
    
    for idx, row in low_grouped.iterrows():
        lat_idx = np.where(lat_unique == row['lat'])[0][0]
        lon_idx = np.where(lon_unique == row['lon_adj'])[0][0]
        TS_low_grid[lat_idx, lon_idx] = row['TS']
        U_low_grid[lat_idx, lon_idx] = row['U']
        V_low_grid[lat_idx, lon_idx] = row['V']
    
    # 转换为摄氏度
    TS_high_c = TS_high_grid - 273.15
    TS_low_c = TS_low_grid - 273.15
    TS_diff = TS_low_c - TS_high_c
    
    # 计算风场差值
    U_diff = U_low_grid - U_high_grid
    V_diff = V_low_grid - V_high_grid
    
    # 添加周期点（避免180度经度线的问题）
    TS_high_cyclic, lon_cyclic = add_cyclic_point(TS_high_c, coord=lon_unique)
    TS_low_cyclic, _ = add_cyclic_point(TS_low_c, coord=lon_unique)
    TS_diff_cyclic, _ = add_cyclic_point(TS_diff, coord=lon_unique)
    
    return {
        'lat': lat_unique,
        'lon': lon_unique,
        'lon_cyclic': lon_cyclic,
        'TS_high': TS_high_cyclic,
        'TS_low': TS_low_cyclic,
        'TS_diff': TS_diff_cyclic,
        'U_high': U_high_grid,
        'U_low': U_low_grid,
        'V_high': V_high_grid,
        'V_low': V_low_grid,
        'U_diff': U_diff,
        'V_diff': V_diff,
        'lon_grid': lon_grid,
        'lat_grid': lat_grid
    }

# === 4. 处理每个季节的数据 ===
seasons = ['winter', 'spring', 'summer', 'autumn']
season_data = {}

for season in seasons:
    print(f"正在处理 {season} 季节数据...")
    df_high_season = df_high[df_high['season'] == season].copy()
    df_low_season = df_low[df_low['season'] == season].copy()
    season_data[season] = process_season_data(df_high_season, df_low_season)

# === 5. 设置颜色和级别 ===
# 自定义温度颜色映射
colors = ["#313695", "#4575b4", "#74add1", "#ffffbf", "#f46d43", "#d73027", "#a50026"]
cmap_temp = LinearSegmentedColormap.from_list("custom_temp", colors)

# 计算全局温度范围（所有季节）
all_TS_high = np.concatenate([season_data[s]['TS_high'] for s in seasons])
all_TS_low = np.concatenate([season_data[s]['TS_low'] for s in seasons])
all_TS_diff = np.concatenate([season_data[s]['TS_diff'] for s in seasons])

vmin = np.floor(np.nanmin([all_TS_high.min(), all_TS_low.min()]))
vmax = np.ceil(np.nanmax([all_TS_high.max(), all_TS_low.max()]))
temp_levels = np.arange(vmin, vmax + 1, 2)
# 使用MaxNLocator自动选择合理的刻度数量（最多8个刻度）
temp_ticks_locator = MaxNLocator(nbins=20, prune='both')
temp_ticks = temp_ticks_locator.tick_values(vmin, vmax)

# 计算温差范围（与plot_x.py一致，使用TwoSlopeNorm以0为中心）
TS_diff_min = np.floor(np.nanmin(all_TS_diff))
TS_diff_max_actual = np.ceil(np.nanmax(all_TS_diff))
# TwoSlopeNorm需要vmin < vcenter=0 < vmax，所以如果最大值是负值，将vmax设为稍大于0
if TS_diff_max_actual <= 0:
    TS_diff_max = 0.1  # 设置为稍大于0以满足TwoSlopeNorm的要求
else:
    TS_diff_max = TS_diff_max_actual

# 生成diff_levels（与plot_x.py一致）
diff_levels = np.arange(TS_diff_min, TS_diff_max + 0.8, 0.8)
# 使用MaxNLocator自动选择合理的刻度数量（与温度图例一致）
diff_ticks_locator = MaxNLocator(nbins=15, prune='both')
diff_ticks = diff_ticks_locator.tick_values(TS_diff_min, TS_diff_max)

# === 6. 绘制四个季节的图 ===
season_names_cn = {
    'winter': 'Winter (Dec-Jan-Feb)',
    'spring': 'Spring (Mar-Apr-May)',
    'summer': 'Summer (Jun-Jul-Aug)',
    'autumn': 'Autumn (Sep-Oct-Nov)'
}

for season in seasons:
    print(f"正在绘制 {season} 季节图...")
    data = season_data[season]
    
    # 创建图形，三个子图
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), 
                            subplot_kw={'projection': ccrs.Robinson()})
    
    # (a) 高CO₂情景
    ax1 = axes[0]
    im1 = ax1.contourf(data['lon_cyclic'], data['lat'], data['TS_high'], 
                       levels=temp_levels, cmap=cmap_temp, 
                       vmin=vmin, vmax=vmax,  # 显式设置范围，确保与子图2一致
                       transform=ccrs.PlateCarree(), extend='both')
    # 使用掩码数组处理NaN值
    U_high_masked = np.ma.masked_invalid(data['U_high'][::2, ::2])
    V_high_masked = np.ma.masked_invalid(data['V_high'][::2, ::2])
    ax1.quiver(data['lon_grid'][::2, ::2], data['lat_grid'][::2, ::2], 
               U_high_masked, V_high_masked, 
               scale=300, color='black', transform=ccrs.PlateCarree(), zorder=2, width=0.003)
    ax1.set_title(f"(a) High CO₂ - {season_names_cn[season]}", fontsize=12, fontweight='bold')
    ax1.contour(lon_paleo, lat_paleo, landfrac, levels=[0.5], 
                colors='black', linewidths=0.5, transform=ccrs.PlateCarree())
    grid = ax1.gridlines(draw_labels=True, linewidth=0.5, color='gray', linestyle='--')
    grid.xlocator = mticker.MultipleLocator(30)
    grid.ylocator = mticker.MultipleLocator(30)
    
    # (b) 低CO₂情景
    ax2 = axes[1]
    im2 = ax2.contourf(data['lon_cyclic'], data['lat'], data['TS_low'], 
                       levels=temp_levels, cmap=cmap_temp, 
                       vmin=vmin, vmax=vmax,  # 显式设置范围，确保与子图1一致
                       transform=ccrs.PlateCarree(), extend='both')
    # 使用掩码数组处理NaN值
    U_low_masked = np.ma.masked_invalid(data['U_low'][::2, ::2])
    V_low_masked = np.ma.masked_invalid(data['V_low'][::2, ::2])
    ax2.quiver(data['lon_grid'][::2, ::2], data['lat_grid'][::2, ::2], 
               U_low_masked, V_low_masked, 
               scale=300, color='black', transform=ccrs.PlateCarree(), zorder=2, width=0.003)
    ax2.set_title(f"(b) Low CO₂ - {season_names_cn[season]}", fontsize=12, fontweight='bold')
    ax2.contour(lon_paleo, lat_paleo, landfrac, levels=[0.5], 
                colors='black', linewidths=0.5, transform=ccrs.PlateCarree())
    grid = ax2.gridlines(draw_labels=True, linewidth=0.5, color='gray', linestyle='--')
    grid.xlocator = mticker.MultipleLocator(30)
    grid.ylocator = mticker.MultipleLocator(30)
    
    # (c) 差值（低 − 高）
    ax3 = axes[2]
    im3 = ax3.contourf(data['lon_cyclic'], data['lat'], data['TS_diff'], 
                       levels=diff_levels, cmap="RdBu_r", 
                       norm=TwoSlopeNorm(vmin=TS_diff_min, vcenter=0, vmax=TS_diff_max),
                       transform=ccrs.PlateCarree(), extend='both')
    # 使用掩码数组处理NaN值
    U_diff_masked = np.ma.masked_invalid(data['U_diff'][::2, ::2])
    V_diff_masked = np.ma.masked_invalid(data['V_diff'][::2, ::2])
    ax3.quiver(data['lon_grid'][::2, ::2], data['lat_grid'][::2, ::2], 
               U_diff_masked, V_diff_masked, 
               scale=50, color='green', transform=ccrs.PlateCarree(), zorder=2, width=0.003)
    ax3.set_title(f"(c) Difference (Low − High) - {season_names_cn[season]}", 
                  fontsize=12, fontweight='bold')
    ax3.contour(lon_paleo, lat_paleo, landfrac, levels=[0.5], 
                colors='black', linewidths=0.5, transform=ccrs.PlateCarree())
    grid = ax3.gridlines(draw_labels=True, linewidth=0.5, color='gray', linestyle='--')
    grid.xlocator = mticker.MultipleLocator(30)
    grid.ylocator = mticker.MultipleLocator(30)
    
    # 调整子图间距：增大 wspace 值来扩大左右间距
    # wspace 值越大，子图间距越大
    # 建议值：0.15=适中，0.20=宽松，0.25=很宽松
    plt.subplots_adjust(wspace=0.20, bottom=0.15, top=0.95)
    
    # 添加颜色条（在调整间距后添加，位置会自动适应）
    # 温度色标（子图1和子图2共享同一个颜色条，使用相同的vmin/vmax确保完全一致）
    cbar_ax1 = fig.add_axes([0.15, 0.05, 0.25, 0.02])
    # 使用ScalarMappable创建独立的颜色条，确保两个子图颜色映射完全一致
    sm1 = ScalarMappable(cmap=cmap_temp, norm=plt.Normalize(vmin=vmin, vmax=vmax))
    sm1.set_array([])
    cb1 = fig.colorbar(sm1, cax=cbar_ax1, orientation='horizontal', ticks=temp_ticks, extend='both')
    cb1.set_label("Surface Temperature (°C)", fontsize=10, labelpad=5)
    cb1.ax.tick_params(labelsize=8, length=3, width=1)
    cb1.ax.tick_params(axis='x', rotation=0)
    
    # 温差色标（与plot_x.py一致，直接基于im3）
    cbar_ax2 = fig.add_axes([0.62, 0.05, 0.25, 0.02])
    cb2 = fig.colorbar(im3, cax=cbar_ax2, orientation='horizontal', ticks=diff_ticks, extend='both')
    cb2.set_label("Δ Temperature (Low − High, °C)", fontsize=10, labelpad=5)
    cb2.ax.tick_params(labelsize=8, length=3, width=1)
    plt.tight_layout()
    
    # 保存图形为SVG格式（矢量图，适合打印和发表，可在网页中直接使用）
    output_file = f"seasonal_{season}.svg"
    plt.savefig(output_file, format='svg', bbox_inches='tight')
    print(f"已保存: {output_file}")
    
    # 可选：同时保存其他格式（如果也需要）
    # output_file_pdf = f"seasonal_{season}.pdf"
    # plt.savefig(output_file_pdf, format='pdf', bbox_inches='tight', dpi=300)
    # print(f"已保存（PDF格式）: {output_file_pdf}")
    
    output_file_png = f"seasonal_{season}.png"
    plt.savefig(output_file_png, dpi=300, bbox_inches='tight')
    print(f"已保存（PNG格式）: {output_file_png}")
    
    plt.show()

print("所有季节图绘制完成！")
