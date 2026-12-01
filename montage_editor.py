"""Interactive placement of cluster averages on a common montage canvas."""
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from ao_montaging import MODELS, fit_montage, fit_transform, manual_link, transform_points
from average_avi import display_limits
from averager_app import dark_title_bar, show_export_folder, theme_figure
from quality_registration import display_detail
from review_enhancements import render_montage_component, write_montages


class MontageEditor:
    def __init__(self, root, source, labels, stacks, partners, links, colors=None, initial_color=None,
                 pending_links=None, coverage=None, on_use=None, approved_suggestions=(), *, verify_overlap=False,
                 initial_model=MODELS[0], landmarks=None, rejected_suggestions=(), linear_coverage=False,
                 tile_bounds=None):
        self.source, self.labels = source, labels
        self.stacks, self.partners, self.links = stacks, partners, links
        self.coverage = coverage
        self.verify_overlap = verify_overlap
        self.linear_coverage = linear_coverage
        self.tile_bounds = tile_bounds or {}
        self.pending_links = pending_links or {model: [] for model in MODELS}
        self.approved_suggestions = set(approved_suggestions)
        self.rejected_suggestions = set(rejected_suggestions)
        self.landmarks = dict(landmarks or {})
        self.points = []
        self.pending = None
        self.views = {}
        self.selected = None
        self.drag = None
        self.undo_stack, self.redo_stack = [], []
        self.active_pane = 0
        self.fused = [False, False, False]
        self.show_points = True
        self.show_names = True
        self.placement_mode = tk.BooleanVar(root, value=True)
        self.warped = tk.BooleanVar(root, value=True)
        self.colors = colors or {'Red / Cyan': (1, 0, 0)}
        self.color = tk.StringVar(root, value=initial_color or next(iter(self.colors)))
        self.window = tk.Toplevel(root)
        self.window.title('Cluster Montage')
        self.remove_background = tk.BooleanVar(self.window, value=False)
        self.model = tk.StringVar(self.window, value=initial_model)
        self.solution_key = None
        self.solution = []
        self.final_window = None
        self.final_render_key = None
        self.final_axes = {}
        self.window.geometry(f'{min(1460, root.winfo_screenwidth() - 50)}x{min(800, root.winfo_screenheight() - 110)}')
        self.window.minsize(900, 440)
        dark_title_bar(self.window)
        heading = ttk.Frame(self.window, padding=(12, 8))
        heading.pack(fill='x')
        largest = max(self.placements(), key=len)
        fixed = next(iter(largest))
        moving = next((i for i in largest if i != fixed), (fixed + 1) % len(stacks))
        link = max(self.unreviewed_suggestions(), key=lambda item: item.confidence, default=None)
        if link is not None:
            fixed, moving = link.fixed, link.moving
        self.fixed = self.picker(heading, 'Fixed cluster', fixed)
        self.moving = self.picker(heading, 'Moving cluster', moving)
        if on_use is None:
            ttk.Button(heading, text='Save montage…', style='Primary.TButton', command=self.save).pack(side='right')
        else:
            ttk.Button(heading, text='Use these joins', style='Primary.TButton',
                       command=lambda: on_use(self)).pack(side='right')
        tools = ttk.Frame(self.window, padding=(12, 0, 12, 6))
        tools.pack(fill='x')
        self.apply_button = ttk.Button(tools, text='Apply landmarks', style='Primary.TButton', command=self.apply)
        self.apply_button.pack(side='left')
        ttk.Button(tools, text='Undo', command=self.undo).pack(side='left', padx=4)
        ttk.Button(tools, text='Delete selected', command=self.delete_point).pack(side='left', padx=4)
        ttk.Button(tools, text='Clear link', command=self.clear_link).pack(side='left')
        self.approve_join = ttk.Button(tools, text='Approve suggested join', command=self.approve_suggestion)
        self.approve_join.pack(side='left', padx=6)
        self.approve_all_joins = None
        if on_use is not None:
            self.approve_all_joins = ttk.Button(tools, text='Approve all suggested', command=self.approve_all_suggestions)
            self.approve_all_joins.pack(side='left')
        self.channel = ttk.Combobox(tools, values=('Confocal preview', 'Fluorescence preview'),
                                   state='readonly', width=21)
        self.channel.current(0)
        self.channel.pack(side='right')
        self.final_button = ttk.Button(tools, text='Final montage…', command=self.show_final)
        self.final_button.pack(side='right', padx=6)
        self.channel.bind('<<ComboboxSelected>>', lambda event: self.draw())
        modes = ttk.Frame(self.window, padding=(12, 0, 12, 6))
        modes.pack(fill='x')
        ttk.Checkbutton(modes, text='Landmark mode (Space)', variable=self.placement_mode,
                        command=self.draw).pack(side='left')
        self.fuse_active = tk.BooleanVar(self.window)
        ttk.Checkbutton(modes, text='Fuse active pane (F)', variable=self.fuse_active,
                        command=self.set_fuse).pack(side='left', padx=8)
        ttk.Checkbutton(modes, text='Warped (T)', variable=self.warped, command=self.draw).pack(side='left')
        picker = ttk.Combobox(modes, values=tuple(self.colors), textvariable=self.color, state='readonly', width=18)
        picker.pack(side='left', padx=8)
        picker.bind('<<ComboboxSelected>>', lambda event: self.draw())
        ttk.Button(modes, text='Fit (R)', command=self.fit).pack(side='left')
        ttk.Label(modes, text='AO transform').pack(side='left', padx=(10, 4))
        transform_picker = ttk.Combobox(modes, values=MODELS, textvariable=self.model, state='readonly', width=12)
        transform_picker.pack(side='left')
        transform_picker.bind('<<ComboboxSelected>>', lambda event: self.change_model())
        self.reject_join = ttk.Button(modes, text='Reject join', command=self.toggle_rejected_join)
        self.reject_join.pack(side='right')
        self.status = ttk.Label(self.window, padding=(12, 3))
        self.status.pack(fill='x')
        self.figure = Figure(layout='constrained')
        self.canvas = FigureCanvasTkAgg(self.figure, self.window)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        self.canvas.mpl_connect('button_press_event', self.click)
        self.canvas.mpl_connect('scroll_event', self.zoom)
        self.canvas.mpl_connect('motion_notify_event', self.move)
        self.canvas.mpl_connect('button_release_event', self.release)
        shortcuts = {'space': lambda: self.toggle(self.placement_mode), 'f': self.toggle_fuse,
                     't': lambda: self.toggle(self.warped), 'r': self.fit, 'v': self.toggle_points,
                     'n': self.toggle_names, 'Delete': self.delete_point, 'Control-z': self.undo,
                     'Control-y': lambda: self.undo(False), 'Escape': self.window.destroy}
        for key, action in shortcuts.items():
            self.window.bind(f'<{key}>', lambda event, command=action: self.key_action(command))
            if len(key) == 1:
                self.window.bind(f'<{key.upper()}>', lambda event, command=action: self.key_action(command))
        self.change_pair()

    def picker(self, parent, label, index):
        ttk.Label(parent, text=label).pack(side='left', padx=(0, 4))
        picker = ttk.Combobox(parent, values=self.labels, state='readonly', width=25)
        picker.current(index)
        picker.pack(side='left', padx=(0, 10))
        picker.bind('<<ComboboxSelected>>', self.change_pair)
        return picker

    def pair(self):
        return self.fixed.current(), self.moving.current()

    def change_pair(self, event=None):
        pair = self.pair()
        if pair in self.landmarks:
            self.points = list(self.landmarks[pair])
        elif pair[::-1] in self.landmarks:
            self.points = [(*moving, *fixed) for fx, fy, mx, my in self.landmarks[pair[::-1]]
                           for fixed, moving in [((fx, fy), (mx, my))]]
        else:
            self.points = []
        self.pending = self.selected = self.drag = None
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.views.clear()
        self.draw()

    def change_model(self):
        try:
            self.placements()
        except ValueError as error:
            self.model.set(self.solution_key[0])
            messagebox.showerror('AO transform', str(error), parent=self.window)
        self.draw()

    def landmark_transform(self, points):
        coords = np.asarray(points)
        return fit_transform(coords[:, :2], coords[:, 2:], self.model.get())

    def placements(self):
        model = self.model.get()
        key = (model, tuple(self.landmarks.items()), frozenset(self.approved_suggestions),
               frozenset(self.rejected_suggestions))
        if key != self.solution_key:
            links = [manual_link(a, b, points, model, self.stacks[b].shape)
                     for (a, b), points in self.landmarks.items()
                     if self.suggestion_key(a, b) not in self.rejected_suggestions]
            explicit = [link for link in self.pending_links[model]
                        if self.suggestion_key(link.fixed, link.moving) in self.approved_suggestions]
            automatic = [link for link in [*self.links[model], *explicit]
                         if self.suggestion_key(link.fixed, link.moving) not in self.rejected_suggestions]
            self.solution = fit_montage(len(self.stacks), automatic, links, model)
            self.solution_key = key
        return self.solution

    def suggestion_key(self, a, b):
        return self.model.get(), min(a, b), max(a, b)

    def unreviewed_suggestions(self):
        for link in self.pending_links[self.model.get()]:
            pair = link.fixed, link.moving
            if (self.suggestion_key(*pair) not in self.approved_suggestions | self.rejected_suggestions
                    and pair not in self.landmarks and pair[::-1] not in self.landmarks):
                yield link

    def direct_suggestion(self):
        model = self.model.get()
        key = self.suggestion_key(*self.pair())
        return next((link for link in [*self.links[model], *self.pending_links[model]]
                     if self.suggestion_key(link.fixed, link.moving) == key), None)

    def toggle_rejected_join(self):
        self.rejected_suggestions.symmetric_difference_update({self.suggestion_key(*self.pair())})
        self.draw()

    def pending_suggestion(self):
        key = self.suggestion_key(*self.pair())
        return next((link for link in self.unreviewed_suggestions()
                     if self.suggestion_key(link.fixed, link.moving) == key), None)

    def approve_suggestion(self):
        link = self.pending_suggestion()
        if link is None:
            return
        self.approved_suggestions.add(self.suggestion_key(link.fixed, link.moving))
        next_link = max(self.unreviewed_suggestions(), key=lambda item: item.confidence, default=None)
        if next_link is None:
            self.draw()
        else:
            self.fixed.current(next_link.fixed)
            self.moving.current(next_link.moving)
            self.change_pair()

    def approve_all_suggestions(self):
        self.approved_suggestions.update(self.suggestion_key(link.fixed, link.moving)
                                         for link in list(self.unreviewed_suggestions()))
        self.draw()

    def apply(self):
        if not self.points:
            return
        fixed, moving = self.pair()
        if fixed == moving:
            return
        previous = self.landmarks.copy()
        key = self.suggestion_key(fixed, moving)
        was_rejected = key in self.rejected_suggestions
        self.rejected_suggestions.discard(key)
        self.landmarks.pop((moving, fixed), None)
        self.landmarks[fixed, moving] = tuple(self.points)
        try:
            components = self.placements()
            for (a, b), points in self.landmarks.items():
                if self.suggestion_key(a, b) in self.rejected_suggestions:
                    continue
                placements = next(component for component in components if a in component)
                link = manual_link(a, b, points, self.model.get(), self.stacks[b].shape)
                residual = transform_points(placements[a], link.fixed_points) - transform_points(
                    placements[b], link.moving_points)
                if np.max(np.linalg.norm(residual, axis=1)) > 3:
                    raise ValueError('This link conflicts with a previously placed landmark link. '
                                     'Clear one of those links or adjust the points.')
        except ValueError as error:
            self.landmarks = previous
            if was_rejected:
                self.rejected_suggestions.add(key)
            messagebox.showerror('Montage landmarks', str(error), parent=self.window)
            return
        self.pending = None
        self.draw()

    @staticmethod
    def key_action(command):
        command()
        return 'break'

    def toggle(self, variable):
        variable.set(not variable.get())
        self.draw()

    def toggle_fuse(self):
        self.fuse_active.set(not self.fuse_active.get())
        self.set_fuse()

    def set_fuse(self):
        self.fused[self.active_pane] = self.fuse_active.get()
        self.draw()

    def toggle_points(self):
        self.show_points = not self.show_points
        self.draw()

    def toggle_names(self):
        self.show_names = not self.show_names
        self.draw()

    def fit(self):
        self.views.clear()
        self.draw()

    def checkpoint(self):
        self.undo_stack.append(tuple(self.points))
        self.redo_stack.clear()

    def undo(self, back=True):
        source, target = (self.undo_stack, self.redo_stack) if back else (self.redo_stack, self.undo_stack)
        if self.pending is not None:
            self.pending = None
        elif source:
            target.append(tuple(self.points))
            self.points[:] = source.pop()
            self.selected = None
        self.draw()

    def delete_point(self):
        if self.selected is not None:
            self.checkpoint()
            self.points.pop(self.selected)
            self.selected = None
        self.pending = None
        self.draw()

    def clear_link(self):
        self.approved_suggestions.discard(self.suggestion_key(*self.pair()))
        self.landmarks.pop(self.pair(), None)
        self.landmarks.pop(self.pair()[::-1], None)
        self.points.clear()
        self.pending = self.selected = None
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.draw()

    def point_position(self, event):
        if event.xdata is None or event.inaxes not in self.figure.axes[:2]:
            return None
        pane = self.figure.axes.index(event.inaxes)
        image = self.stacks[self.pair()[pane]]
        x, y = event.xdata, event.ydata
        if not (0 <= x < image.shape[1] and 0 <= y < image.shape[0]):
            return None
        if not np.isfinite(image[min(round(y), image.shape[0] - 1), min(round(x), image.shape[1] - 1)]):
            return None
        return pane, float(x), float(y)

    def click(self, event):
        if event.inaxes not in self.figure.axes:
            return
        self.canvas.get_tk_widget().focus_set()
        self.active_pane = self.figure.axes.index(event.inaxes)
        self.fuse_active.set(self.fused[self.active_pane])
        if event.button in (2, 3):
            axis = event.inaxes
            self.drag = ('pan', self.active_pane, event.x, event.y, axis.get_xlim(), axis.get_ylim(),
                         axis.bbox.width, axis.bbox.height)
            self.draw()
            return
        pos = self.point_position(event)
        if event.button != 1 or pos is None or not self.placement_mode.get() or self.pair()[0] == self.pair()[1]:
            self.draw()
            return
        pane, x, y = pos
        modifiers = getattr(event.guiEvent, 'state', 0)
        if pane == 1 and (modifiers & 1 or 'shift' in (event.key or '')):
            self.drag = ('pair', x, y)
            self.pending = pos
        elif modifiers & 4 or 'control' in (event.key or ''):
            other = self.stacks[self.pair()[1 - pane]]
            if round(x) < other.shape[1] and round(y) < other.shape[0] and np.isfinite(other[round(y), round(x)]):
                self.append_point((x, y, x, y))
        elif self.pending is not None and self.pending[0] != pane:
            previous = self.pending[1:]
            self.append_point((*previous, x, y) if pane == 1 else (x, y, *previous))
        else:
            coordinates = [p[2*pane:2*pane+2] for p in self.points]
            if coordinates and self.show_points:
                distances = np.linalg.norm(event.inaxes.transData.transform(coordinates) - [event.x, event.y], axis=1)
                nearest = int(np.argmin(distances))
                if distances[nearest] <= 12:
                    self.selected, self.pending = nearest, None
                    self.drag = ('point', nearest, pane, tuple(self.points))
                    self.draw()
                    return
            self.pending, self.selected = pos, None
            self.draw()
            self.window.after_idle(lambda point=pos: self.move_cursor(point))
            return
        self.draw()

    def append_point(self, pair):
        self.checkpoint()
        self.points.append(pair)
        self.selected, self.pending = len(self.points) - 1, None

    def move_cursor(self, point):
        if not self.window.winfo_exists() or point != self.pending:
            return
        pane, x, y = point
        transform = self.pair_transform()
        xy = transform_points(transform if pane else np.linalg.inv(transform), [x, y])
        axis = self.figure.axes[1-pane]
        sx, sy = axis.transData.transform(xy)
        if axis.bbox.contains(sx, sy):
            widget = self.canvas.get_tk_widget()
            widget.event_generate('<Motion>', x=round(sx), y=widget.winfo_height()-round(sy), warp=True)

    def move(self, event):
        if self.drag is None:
            return
        if self.drag[0] == 'pan':
            _, pane, x, y, xlim, ylim, width, height = self.drag
            dx, dy = (event.x-x)*(xlim[1]-xlim[0])/width, (event.y-y)*(ylim[1]-ylim[0])/height
            self.views[pane] = ((xlim[0]-dx, xlim[1]-dx), (ylim[0]-dy, ylim[1]-dy))
            self.apply_view(pane)
        elif self.drag[0] == 'point':
            _, number, pane, _ = self.drag
            pos = self.point_position(event)
            if pos is not None and pos[0] == pane:
                old = self.points[number]
                self.points[number] = (*pos[1:], *old[2:]) if pane == 0 else (*old[:2], *pos[1:])
                self.draw()

    def release(self, event):
        if self.drag is None:
            return
        kind, *details = self.drag
        self.drag = None
        if kind == 'point' and tuple(self.points) != details[2]:
            self.undo_stack.append(details[2])
            self.redo_stack.clear()
        elif kind == 'pair':
            pos = self.point_position(event)
            if pos is not None:
                self.append_point((*pos[1:], *details))
            self.pending = None
        if kind != 'pan':
            self.draw()

    def apply_view(self, pane):
        axis = self.figure.axes[pane]
        axis.set_xlim(*self.views[pane][0])
        axis.set_ylim(*self.views[pane][1])
        self.canvas.draw_idle()

    def zoom(self, event):
        if event.inaxes not in self.figure.axes or event.xdata is None:
            return
        axis = event.inaxes
        pane = self.figure.axes.index(axis)
        scale = .8 if event.step > 0 else 1.25
        self.views[pane] = tuple(tuple(center + (edge - center) * scale for edge in bounds)
                                 for center, bounds in zip((event.xdata, event.ydata),
                                                           (axis.get_xlim(), axis.get_ylim())))
        self.apply_view(pane)

    def pair_transform(self, component=None):
        if not self.warped.get():
            return np.eye(3)
        if self.points:
            try:
                return self.landmark_transform(self.points)
            except ValueError:
                pass  # Keep the automatic preview while editing a degenerate draft.
        suggestion = self.pending_suggestion()
        if suggestion is None and self.suggestion_key(*self.pair()) in self.rejected_suggestions:
            suggestion = self.direct_suggestion()
        if suggestion is not None:
            return suggestion.transform if suggestion.fixed == self.fixed.current() else np.linalg.inv(suggestion.transform)
        fixed, moving = self.pair()
        if component is None:
            component = next(group for group in self.placements() if fixed in group)
        return np.linalg.solve(component[fixed], component[moving]) if moving in component else np.eye(3)

    def fused_pixels(self, fixed, moving, transform, pane):
        def align(image, matrix, shape):
            mask = np.isfinite(image)
            size = shape[::-1]
            raw = cv2.warpAffine(np.where(mask, image, 0).astype(np.float32), matrix[:2], size)
            coverage = cv2.warpAffine(mask.astype(np.float32), matrix[:2], size)
            return np.divide(raw, coverage, where=coverage > 0, out=np.full_like(raw, np.nan))

        if pane == 0:
            moving = align(moving, transform, fixed.shape)
        else:
            fixed = align(fixed, np.linalg.inv(transform), moving.shape)
        low, high = display_limits(self.stacks[self.fixed.current()])
        ref_channels = np.asarray(self.colors[self.color.get()], dtype=bool)
        overlay = np.where(ref_channels, fixed[..., None], moving[..., None])
        return np.clip((np.nan_to_num(overlay, nan=low) - low) / (high - low), 0, 1)

    def draw(self):
        self.figure.clear()
        axes = self.figure.subplots(1, 3)
        fixed, moving = self.pair()
        components = self.placements()
        selected = next(component for component in components if fixed in component)
        transform = self.pair_transform(selected)
        pair_images = (self.stacks[fixed], self.stacks[moving])
        for i, (axis, number, title) in enumerate(zip(axes[:2], (fixed, moving), ('Fixed', 'Moving'))):
            if self.fused[i]:
                axis.imshow(self.fused_pixels(*pair_images, transform, i), interpolation='nearest')
                axis.set_title(f'{title} · {self.labels[number]} · fused')
                axis.axis('off')
            else:
                self.show(axis, self.stacks[number], f'{title} · {self.labels[number]}')
            if number in self.tile_bounds:
                left, top, right, bottom = self.tile_bounds[number]
                axis.set_xlim(left - .5, right - .5)
                axis.set_ylim(bottom - .5, top - .5)
        status = f'{len(components)} groups · {len(self.points)} landmark pairs · {self.model.get()}'
        instruction = 'Click a feature in both panes, then Apply landmarks.'
        suggestion = self.pending_suggestion()
        key = self.suggestion_key(fixed, moving)
        rejected = key in self.rejected_suggestions
        if fixed == moving:
            instruction = 'Choose two different clusters.'
        elif rejected:
            instruction = 'Direct join rejected. Restore it or apply revised landmarks.'
        elif suggestion is not None:
            instruction = 'Uncertain join · press F to inspect the proposed overlay, then approve or place landmarks.'
        elif self.suggestion_key(fixed, moving) in self.approved_suggestions and not any(self.unreviewed_suggestions()):
            instruction = 'All suggested joins for this transform are reviewed.'
        elif moving not in selected:
            instruction = 'No automatic link here. ' + instruction
        if not self.placement_mode.get():
            instruction = 'Navigation mode · Space to place landmarks.'
        elif self.pending:
            instruction = 'Click the corresponding point in the other image.'
        channel = 'fluorescence' if self.channel.current() == 1 else 'confocal'
        draft = bool(self.points) and tuple(self.points) != self.landmarks.get(self.pair())
        try:
            if self.fused[2]:
                axes[2].imshow(self.fused_pixels(*pair_images, transform, 0), interpolation='nearest')
                axes[2].set_title('Pair overlay · warped' if self.warped.get() else 'Pair overlay · raw')
                axes[2].axis('off')
            else:
                preview = {fixed: np.eye(3), moving: transform} if draft and fixed != moving else selected
                images, _ = render_montage_component(self.stacks, self.partners, preview, self.coverage,
                                                     verify_overlap=self.verify_overlap,
                                                     linear_coverage=self.linear_coverage, tile_bounds=self.tile_bounds)
                if not self.warped.get():
                    raw = self.partners[moving] if channel == 'fluorescence' else self.stacks[moving]
                    images = {channel: raw} if raw is not None else {}
                if channel in images:
                    title = (f'{channel.title()} draft alignment' if self.warped.get() and draft else
                             f'{channel.title()} montage · {len(selected)} clusters' if self.warped.get()
                             else f'{channel.title()} moving tile · raw')
                    self.show(axes[2], images[channel], title)
                else:
                    axes[2].text(.5, .5, 'No fluorescence in this group', ha='center', transform=axes[2].transAxes)
                    axes[2].axis('off')
        except ValueError as error:
            instruction = str(error)
            axes[2].axis('off')
        self.status.configure(text=f'{status} · {instruction}')
        self.apply_button.configure(state='normal' if self.points and fixed != moving else 'disabled')
        self.approve_join.configure(state='normal' if suggestion is not None else 'disabled')
        direct = self.direct_suggestion() or self.pair() in self.landmarks or self.pair()[::-1] in self.landmarks
        self.reject_join.configure(text='Restore join' if rejected else 'Reject join',
                                   state='normal' if fixed != moving and (rejected or direct) else 'disabled')
        if self.approve_all_joins is not None:
            self.approve_all_joins.configure(state='normal' if any(self.unreviewed_suggestions()) else 'disabled')
        theme_figure(self.figure)
        axes[self.active_pane].title.set(color='#55e7ff', fontweight='bold')
        if self.show_points:
            for number, (fx, fy, mx, my) in enumerate(self.points):
                color = '#ffe068' if self.selected == number else '#55e7ff'
                self.mark(axes[0], fx, fy, str(number + 1), color)
                self.mark(axes[1], mx, my, str(number + 1), color)
            if self.pending:
                pane, x, y = self.pending
                self.mark(axes[pane], x, y, '…', '#ff9de6')
        for pane, (xlim, ylim) in self.views.items():
            axes[pane].set_xlim(*xlim)
            axes[pane].set_ylim(*ylim)
        self.canvas.draw_idle()
        self.update_final()

    @staticmethod
    def show(axis, image, title):
        axis.imshow(image, cmap='gray', clim=display_limits(image), interpolation='nearest')
        axis.set_title(title)
        axis.axis('off')

    def mark(self, axis, x, y, text, color):
        axis.plot(x, y, 'o', markerfacecolor='none', markeredgecolor='#101010', markeredgewidth=4, markersize=11)
        axis.plot(x, y, 'o', markerfacecolor='none', markeredgecolor=color, markeredgewidth=2, markersize=11)
        if self.show_names:
            axis.annotate(text, (x, y), xytext=(8, 8), textcoords='offset points', color='white',
                          bbox={'facecolor': '#202028', 'edgecolor': color})

    def show_final(self):
        if self.final_window is None:
            window = self.final_window = tk.Toplevel(self.window)
            window.title('Final Montage')
            width = min(1220, window.winfo_screenwidth() - 50)
            height = min(820, window.winfo_screenheight() - 110)
            window.geometry(f'{width}x{height}')
            window.minsize(550, 370)
            window.protocol('WM_DELETE_WINDOW', self.close_final)
            window.bind('<Escape>', lambda event: self.close_final())
            toolbar = ttk.Frame(window, padding=(12, 8))
            toolbar.pack(fill='x')
            self.final_group = ttk.Combobox(toolbar, state='readonly', width=24)
            self.final_group.pack(side='left')
            channels = ('Confocal', 'Fluorescence') if any(image is not None for image in self.partners) else ('Confocal',)
            self.final_channel = ttk.Combobox(toolbar, values=channels, state='readonly', width=16)
            self.final_channel.current(0)
            self.final_channel.pack(side='left', padx=8)
            for picker in (self.final_group, self.final_channel):
                picker.bind('<<ComboboxSelected>>', lambda event: self.update_final())
            ttk.Checkbutton(toolbar, text='Remove background', variable=self.remove_background,
                            command=self.update_final).pack(side='left', padx=(0, 12))
            self.final_summary = ttk.Label(toolbar, style='Muted.TLabel')
            self.final_summary.pack(side='left', fill='x', expand=True)
            self.final_figure = Figure(layout='constrained')
            self.final_canvas = FigureCanvasTkAgg(self.final_figure, window)
            self.final_canvas.get_tk_widget().pack(fill='both', expand=True)
            self.final_canvas.mpl_connect('button_press_event', self.open_final_group)
            window.update_idletasks()
            dark_title_bar(window)
        self.update_final()
        self.final_window.lift()

    def close_final(self):
        if self.final_window is not None:
            self.final_window.destroy()
            self.final_window = None
            self.final_render_key = None

    def open_final_group(self, event):
        index = self.final_axes.get(event.inaxes)
        if event.button == 1 and index is not None and self.final_group.current() == 0:
            self.final_group.current(index + 1)
            self.update_final()

    def update_final(self):
        if self.final_window is None:
            return
        components = self.placements()
        labels = [f'Group {i + 1} · {len(component)} clusters' if len(component) > 1
                  else f'Unmatched tile {i + 1}' for i, component in enumerate(components)]
        previous = self.final_group.current()
        self.final_group.configure(values=('All groups', *labels))
        group = previous if 0 <= previous <= len(components) else 0
        # After adding or removing links, return to the overview of the new groups.
        if self.final_render_key and self.solution_key != self.final_render_key[0]:
            group = 0
        self.final_group.current(group)
        channel = self.final_channel.get().lower()
        remove_background = self.remove_background.get()
        key = self.solution_key, group, channel, remove_background
        if key == self.final_render_key:
            return
        self.final_render_key = key
        self.final_summary.configure(text=f'{len(self.stacks)} cluster averages · {len(components)} groups · {self.model.get()}')
        indices = [group - 1] if group else list(range(len(components)))
        columns = min(3, max(1, int(np.ceil(np.sqrt(len(indices))))))
        rows = (len(indices) + columns - 1) // columns
        figure = self.final_figure
        figure.clear()
        axes = figure.subplots(rows, columns, squeeze=False).ravel()
        self.final_axes = {}
        for axis, index in zip(axes, indices):
            try:
                images, _ = render_montage_component(self.stacks, self.partners, components[index], self.coverage,
                                                     verify_overlap=self.verify_overlap,
                                                     linear_coverage=self.linear_coverage, tile_bounds=self.tile_bounds)
                if channel in images:
                    image = images[channel]
                    self.show(axis, display_detail(image) if remove_background else image, labels[index])
                    self.final_axes[axis] = index
                else:
                    axis.set_title(f'{labels[index]} · no {channel} data')
                    axis.axis('off')
            except ValueError as error:
                axis.text(.5, .5, str(error), ha='center', va='center', wrap=True, transform=axis.transAxes)
                axis.set_title(labels[index])
                axis.axis('off')
        for axis in axes[len(indices):]:
            axis.axis('off')
        theme_figure(figure)
        self.final_canvas.draw_idle()

    def save(self):
        components = self.placements()
        metadata = [{'fixed': self.labels[a], 'moving': self.labels[b], 'pairs': points}
                    for (a, b), points in self.landmarks.items()
                    if self.suggestion_key(a, b) not in self.rejected_suggestions]
        approved = [[self.labels[a], self.labels[b]] for model, a, b in sorted(self.approved_suggestions)
                    if model == self.model.get() and (model, a, b) not in self.rejected_suggestions]
        try:
            path = write_montages(self.source.parent, self.source, self.stacks, self.partners, self.labels,
                                  components, metadata, transform_model=self.model.get(), coverage=self.coverage,
                                  approved_suggestions=approved, remove_background=self.remove_background.get(),
                                  verify_overlap=self.verify_overlap)
        except (OSError, ValueError) as error:
            messagebox.showerror('Save montage', str(error), parent=self.window)
        else:
            show_export_folder(self.status, path, f'Montage saved to {path}')
