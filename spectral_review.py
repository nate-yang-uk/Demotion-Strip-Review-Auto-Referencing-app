"""Large registered-average preview with radial frequency controls."""
from dataclasses import replace
import tkinter as tk
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from matplotlib.widgets import SpanSelector
import numpy as np

from average_avi import display_limits
from averager_app import dark_title_bar, theme_figure
from spectral_filter import MAX_RADIAL_FREQUENCY, RadialSpectrum, SpectralBand, welch_ring_spectrum


BAND_COLORS = {'Keep': '#67d8ae', 'Remove': '#ffc16e'}
RING_COLOR = '#ffe164'


class SpectrumWindow(tk.Toplevel):
    def __init__(self, parent, on_close):
        super().__init__(parent)
        width = min(1480, self.winfo_screenwidth() - 60)
        height = min(960, self.winfo_screenheight() - 95)
        self.geometry(f'{width}x{height}')
        self.minsize(790, 500)
        self.title('Spectrum and Yellott’s ring')
        self.protocol('WM_DELETE_WINDOW', on_close)
        self.bind('<Escape>', lambda event: on_close())
        self.average = None
        self.bands = None
        self.selector = None
        self.mode = tk.StringVar(self, 'Remove')
        self.preview = tk.BooleanVar(self)
        self.show_slope = tk.BooleanVar(self)
        self.heading = tk.StringVar(self)
        self.peak_label = tk.StringVar(self)
        ttk.Label(self, textvariable=self.heading, padding=(10, 5)).pack(fill='x')
        self.create_band_controls()
        self.create_ring_controls()
        self.figure = Figure(layout='constrained')
        self.canvas = FigureCanvasTkAgg(self.figure, self)
        self.canvas.get_tk_widget().pack(fill='both', expand=True, padx=8, pady=(0, 5))
        self.update_idletasks()
        dark_title_bar(self)

    def create_band_controls(self):
        bar = ttk.Frame(self, padding=(10, 2))
        bar.pack(fill='x')
        ttk.Label(bar, text='New band').pack(side='left', padx=(0, 4))
        mode = ttk.Combobox(bar, textvariable=self.mode, values=tuple(BAND_COLORS), state='readonly', width=8)
        mode.pack(side='left', padx=(0, 10))
        self.band_list = ttk.Combobox(bar, state='disabled', width=25)
        self.band_list.pack(side='left')
        self.band_list.bind('<<ComboboxSelected>>', lambda event: self.draw_selection())
        self.switch = ttk.Button(bar, text='Switch band type', command=self.switch_band)
        self.switch.pack(side='left', padx=4)
        self.delete = ttk.Button(bar, text='Delete band', command=self.delete_band)
        self.delete.pack(side='left')
        self.clear = ttk.Button(bar, text='Clear all', command=self.clear_bands)
        self.clear.pack(side='left', padx=(4, 8))
        self.toggle = ttk.Checkbutton(bar, text='Filtered preview', variable=self.preview, command=self.update_image)
        self.toggle.pack(side='left')

    def create_ring_controls(self):
        bar = ttk.Frame(self, padding=(10, 5))
        bar.pack(fill='x')
        self.slope_toggle = ttk.Checkbutton(bar, text='Show radial slope', variable=self.show_slope,
                                            command=self.update_profile)
        self.slope_toggle.pack(side='left', padx=(0, 6))
        self.mark = ttk.Button(bar, text='Mark peak in band', command=self.mark_peak)
        self.mark.pack(side='left')
        self.clear_peak = ttk.Button(bar, text='Clear marker', command=self.clear_ring)
        self.clear_peak.pack(side='left', padx=4)
        ttk.Label(bar, textvariable=self.peak_label, style='Muted.TLabel').pack(side='left', padx=4)

    def load_average(self, average, bands, title):
        if average is self.average and bands is self.bands and title == self.heading.get():
            return
        if self.selector is not None:
            self.selector.disconnect_events()
        if bands is not self.bands:
            self.preview.set(bool(bands))
        self.average = average
        self.bands = bands
        self.heading.set(title)
        self.peak = None
        self.figure.clear()
        layout = self.figure.add_gridspec(2, 2, width_ratios=(1.65, 1), height_ratios=(1.15, 1))
        image_axis = self.figure.add_subplot(layout[:, 0])
        self.map_axis = self.figure.add_subplot(layout[0, 1])
        self.axis = self.figure.add_subplot(layout[1, 1])
        image = average.image()
        self.artist = image_axis.imshow(image, cmap='gray', interpolation='nearest', clim=display_limits(image))
        image_axis.axis('off')
        self.spectrum = RadialSpectrum(image)
        self.ring = welch_ring_spectrum(image)
        self.spans = []
        self.map_markers = []
        self.draw_power_map()
        self.profile, = self.axis.plot([], [], color='#9cc9f7', linewidth=1.2)
        self.axis.set(xlabel='Spatial frequency (cycles/pixel)', xlim=(0., MAX_RADIAL_FREQUENCY))
        self.axis.set_title('Drag across the radial plot to add a band', fontsize=10)
        self.axis.grid(alpha=.2)
        self.selector = SpanSelector(self.axis, self.add_band, 'horizontal', minspan=.0005, button=[1],
                                     props={'facecolor': '#93caff', 'edgecolor': '#b5dcff', 'alpha': .44})
        self.slope_toggle.configure(state='normal' if self.ring is not None else 'disabled')
        self.update_profile()
        self.update_bands(self.band_list.current())
        self.clear_ring()
        theme_figure(self.figure)

    def draw_power_map(self):
        axis = self.map_axis
        axis.set_aspect('equal')
        if self.ring is None:
            axis.text(.5, .5, 'Welch spectrum unavailable', ha='center', va='center', transform=axis.transAxes)
            axis.axis('off')
            return
        power = self.ring.power_map
        log_power = 10. * np.log10(np.maximum(power / power.max(), 1e-10))
        low, high = np.percentile(log_power, (8, 99.7))
        side = power.shape[0]
        first = -(side // 2 + .5) / side
        last = first + 1.
        axis.imshow(log_power, origin='lower', extent=(first, last, first, last), cmap='magma',
                    clim=(low, max(low + 1., high)), interpolation='nearest')
        axis.set_xticks((-.4, 0., .4))
        axis.set_yticks((-.4, 0., .4))
        axis.set_title(f'2D Welch power · {self.ring.tiles} tiles', fontsize=10)
        axis.set_xlabel('Horizontal frequency (cycles/pixel)', fontsize=8)
        axis.set_ylabel('Vertical frequency', fontsize=8)

    def update_profile(self):
        if self.ring is None:
            frequency, power = self.spectrum.power_profile()
            label = 'Single FFT power (dB)'
        elif self.show_slope.get():
            frequency, power = self.ring.frequency, self.ring.slope
            label = 'Normalized power slope'
        else:
            frequency, power = self.ring.frequency, self.ring.relative_power
            label = 'Welch power (dB)'
        self.profile.set_data(frequency, power)
        self.axis.set_ylabel(label)
        self.axis.relim()
        self.axis.autoscale_view(scalex=False)
        self.canvas.draw_idle()

    def add_band(self, low, high):
        low, high = max(0., low), min(MAX_RADIAL_FREQUENCY, high)
        if high > low:
            self.bands.append(SpectralBand(self.mode.get(), low, high))
            self.preview.set(True)
            self.update_bands(len(self.bands) - 1)

    def switch_band(self):
        index = self.band_list.current()
        if index >= 0:
            band = self.bands[index]
            mode = 'Keep' if band.mode == 'Remove' else 'Remove'
            self.bands[index] = replace(band, mode=mode)
            self.preview.set(True)
            self.update_bands(index)

    def delete_band(self):
        index = self.band_list.current()
        if index >= 0:
            del self.bands[index]
            self.update_bands(index)

    def clear_bands(self):
        self.bands.clear()
        self.update_bands(0)

    def update_bands(self, selected):
        self.filtered_image = None
        values = [f'{i}. {band.mode} {band.low:.4f}–{band.high:.4f}' for i, band in enumerate(self.bands, 1)]
        self.band_list.configure(values=values, state='readonly' if values else 'disabled')
        if values:
            self.band_list.current(max(0, min(selected, len(values) - 1)))
        else:
            self.band_list.set('No bands selected')
            self.preview.set(False)
        for control in (self.switch, self.delete, self.clear, self.toggle):
            control.configure(state='normal' if values else 'disabled')
        self.mark.configure(state='normal' if values and self.ring is not None else 'disabled')
        self.draw_selection()
        self.update_image()

    def draw_selection(self):
        for artist in (*self.spans, *self.map_markers):
            artist.remove()
        index = self.band_list.current()
        self.spans = [self.axis.axvspan(band.low, band.high, facecolor=BAND_COLORS[band.mode],
                                       edgecolor=BAND_COLORS[band.mode], alpha=.40 if i == index else .20)
                      for i, band in enumerate(self.bands)]
        self.map_markers = []
        if index >= 0:
            band = self.bands[index]
            next_mode = 'Keep' if band.mode == 'Remove' else 'Remove'
            self.switch.configure(text=f'Switch to {next_mode}')
            if self.ring is not None:
                for frequency in (band.low, band.high):
                    self.mark_radius(frequency, BAND_COLORS[band.mode], '--')
        else:
            self.switch.configure(text='Switch band type')
        if self.peak is not None:
            self.mark_radius(self.peak, RING_COLOR, '-')
            self.spans.append(self.axis.axvline(self.peak, color=RING_COLOR, linewidth=1.3))
        self.canvas.draw_idle()

    def mark_radius(self, radius, color, style):
        circle = Circle((0., 0.), radius, facecolor='none', edgecolor=color, linestyle=style, linewidth=1.1)
        self.map_axis.add_artist(circle)
        self.map_markers.append(circle)

    def mark_peak(self):
        index = self.band_list.current()
        if index < 0 or self.ring is None:
            return
        band = self.bands[index]
        self.peak = self.ring.peak_in_band(band.low, band.high)
        if self.peak is None:
            self.peak_label.set('No prominent peak with angular support in this band.')
        else:
            self.peak_label.set(f'Candidate ring {self.peak:.3f} cycles/px · {1. / self.peak:.1f} px per cycle')
        self.clear_peak.configure(state='normal' if self.peak is not None else 'disabled')
        self.draw_selection()

    def clear_ring(self):
        self.peak = None
        message = ('Select a band around a peak to measure its ring.' if self.ring is not None else
                   'A Welch spectrum is unavailable for this average.')
        self.peak_label.set(message)
        self.clear_peak.configure(state='disabled')
        self.draw_selection()

    def update_image(self):
        active = bool(self.bands) and self.preview.get()
        if active and self.filtered_image is None:
            self.filtered_image = self.spectrum.filter(self.bands)
        self.artist.set_data(self.filtered_image if active else self.spectrum.image)
        self.artist.axes.set_title('Filtered preview' if active else 'Original registered average')
        self.canvas.draw_idle()

    def destroy(self):
        if self.selector is not None:
            self.selector.disconnect_events()
        super().destroy()
