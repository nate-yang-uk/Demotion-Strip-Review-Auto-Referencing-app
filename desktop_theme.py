"""Shared dark theme for Tk and Matplotlib windows."""
import ctypes
import os
from tkinter import ttk


COLORS = dict(background='#1e1e1e', panel='#242424', field='#303039',
              border='#575762', text='#f1f1f1', muted='#aeb7c4', blue='#378bdb')


def apply_theme(root):
    style = ttk.Style(root)
    style.theme_use('clam')
    style.configure('.', background=COLORS['background'], foreground=COLORS['text'],
                    font=('Segoe UI', 10), bordercolor=COLORS['border'],
                    lightcolor=COLORS['border'], darkcolor=COLORS['border'])
    style.configure('TFrame', background=COLORS['background'])
    style.configure('TNotebook', background=COLORS['background'], bordercolor=COLORS['border'])
    style.configure('TNotebook.Tab', background=COLORS['panel'], foreground=COLORS['muted'], padding=(12, 6))
    style.map('TNotebook.Tab', background=[('selected', COLORS['field']), ('active', COLORS['border'])],
              foreground=[('selected', COLORS['text'])])
    style.configure('TLabelframe', background=COLORS['background'], bordercolor=COLORS['border'])
    style.configure('TLabelframe.Label', font=('Segoe UI', 11, 'bold'))
    style.configure('TLabel', background=COLORS['background'])
    style.configure('Muted.TLabel', foreground=COLORS['muted'])
    style.configure('Heading.TLabel', font=('Segoe UI', 20, 'bold'))
    style.configure('Treeview', background=COLORS['panel'], fieldbackground=COLORS['panel'],
                    stripedbackground=COLORS['field'], foreground=COLORS['text'])
    style.map('Treeview', background=[('selected', '#284c6f'), ('disabled', COLORS['panel'])],
              foreground=[('selected', COLORS['text']), ('disabled', COLORS['muted'])])
    style.configure('Treeview.Heading', background=COLORS['field'], foreground=COLORS['text'])
    style.map('Treeview.Heading', background=[('active', COLORS['border'])])
    for name in ('Vertical.TScrollbar', 'Horizontal.TScrollbar'):
        style.configure(name, background=COLORS['border'], troughcolor=COLORS['panel'],
                        arrowcolor=COLORS['text'], lightcolor=COLORS['border'], darkcolor=COLORS['border'])
        style.map(name, background=[('pressed', '#6b6b78'), ('active', '#626270')])
    style.configure('TCheckbutton', background=COLORS['background'], foreground=COLORS['text'],
                    indicatorbackground=COLORS['field'], indicatorforeground=COLORS['text'],
                    upperbordercolor=COLORS['border'], lowerbordercolor=COLORS['border'])
    style.map('TCheckbutton', background=[('disabled', COLORS['background']), ('active', COLORS['panel'])],
              foreground=[('disabled', COLORS['muted'])],
              indicatorbackground=[('disabled', COLORS['panel']), ('selected', '#284c6f'),
                                   ('pressed', COLORS['border'])],
              indicatorforeground=[('disabled', COLORS['muted'])])
    style.configure('TButton', background=COLORS['panel'], padding=(14, 9), borderwidth=0)
    style.map('TButton', background=[('active', COLORS['field']), ('disabled', COLORS['panel'])],
              foreground=[('disabled', '#737783')])
    style.configure('Primary.TButton', background=COLORS['blue'], font=('Segoe UI', 10, 'bold'))
    style.map('Primary.TButton', background=[('disabled', '#284c6f'), ('active', '#479bea')])
    for name in ('TEntry', 'TSpinbox', 'TCombobox'):
        style.configure(name, fieldbackground=COLORS['field'], background=COLORS['panel'],
                        foreground=COLORS['text'], insertcolor=COLORS['text'],
                        arrowcolor=COLORS['text'], padding=5)
        style.map(name, fieldbackground=[('disabled', COLORS['panel']), ('readonly', COLORS['field'])],
                  foreground=[('disabled', '#737783'), ('readonly', COLORS['text'])],
                  selectbackground=[('!disabled', COLORS['blue'])])
    style.configure('Horizontal.TProgressbar', background=COLORS['blue'],
                    troughcolor=COLORS['panel'], bordercolor=COLORS['panel'])
    root.configure(background=COLORS['background'])
    root.option_add('*TCombobox*Listbox.background', COLORS['field'])
    root.option_add('*TCombobox*Listbox.foreground', COLORS['text'])
    root.option_add('*TCombobox*Listbox.selectBackground', COLORS['blue'])


def theme_figure(figure):
    figure.set_facecolor(COLORS['background'])
    for ax in figure.axes:
        ax.set_facecolor(COLORS['panel'])
        ax.tick_params(colors=COLORS['muted'])
        ax.title.set_color(COLORS['text'])
        ax.xaxis.label.set_color(COLORS['muted'])
        ax.yaxis.label.set_color(COLORS['muted'])
        for text in ax.texts:
            text.set_color(COLORS['muted'])
        for spine in ax.spines.values():
            spine.set_edgecolor(COLORS['border'])
    for text in figure.texts:
        text.set_color(COLORS['text'])


def dark_title_bar(root):
    if os.name != 'nt':
        return
    from ctypes import wintypes
    get_parent = ctypes.windll.user32.GetParent
    get_parent.argtypes, get_parent.restype = [wintypes.HWND], wintypes.HWND
    hwnd = get_parent(root.winfo_id()) or root.winfo_id()
    setter = ctypes.windll.dwmapi.DwmSetWindowAttribute
    setter.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
    dark = ctypes.c_int(1)
    setter(hwnd, 20, ctypes.byref(dark), ctypes.sizeof(dark))
    # Explicit caption color also keeps an inactive title bar dark on Windows 11.
    caption = wintypes.DWORD(0x001e1e1e)
    setter(hwnd, 35, ctypes.byref(caption), ctypes.sizeof(caption))
