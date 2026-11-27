"""Physics calculations from an object trajectory."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import savgol_filter


class PhysicsCalculator:
    """Estimate projectile motion metrics from pixel-coordinate tracking data."""

    def __init__(
        self,
        track: list[dict[str, float | int]],
        meters_per_pixel: float | None = None,
    ) -> None:
        if len(track) < 5:
            raise ValueError("At least 5 tracking points are required.")
        if meters_per_pixel is not None and (
            not math.isfinite(meters_per_pixel) or meters_per_pixel <= 0
        ):
            raise ValueError("meters_per_pixel must be a finite positive number.")

        try:
            self.times = np.asarray([float(point["time_sec"]) for point in track])
            self.x_pixels = np.asarray([float(point["x"]) for point in track])
            self.y_pixels = np.asarray([float(point["y"]) for point in track])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "Each tracking point must contain numeric time_sec, x, and y values."
            ) from exc
        if not (
            np.all(np.isfinite(self.times))
            and np.all(np.isfinite(self.x_pixels))
            and np.all(np.isfinite(self.y_pixels))
        ):
            raise ValueError("Tracking points must contain only finite numbers.")
        if np.any(np.diff(self.times) <= 0):
            raise ValueError("Tracking point times must be strictly increasing.")
        self.meters_per_pixel = meters_per_pixel

    @staticmethod
    def _window_size(point_count: int) -> int:
        """Return an odd Savitzky-Golay window valid for the point count."""
        window = min(11, point_count if point_count % 2 else point_count - 1)
        if window < 3:
            raise ValueError("At least 3 points are required for smoothing.")
        return window

    @staticmethod
    def _r_squared(actual: np.ndarray, predicted: np.ndarray) -> float:
        residual = float(np.sum((actual - predicted) ** 2))
        total = float(np.sum((actual - np.mean(actual)) ** 2))
        return 1.0 if total == 0 else max(0.0, 1.0 - residual / total)

    @staticmethod
    def _bounce_indices(y_up: np.ndarray, times: np.ndarray) -> list[int]:
        """Find floor contacts where vertical velocity changes downward to upward."""
        velocity = np.gradient(y_up, times)
        indices: list[int] = []
        for index in range(1, len(y_up) - 1):
            if (
                y_up[index] <= y_up[index - 1]
                and y_up[index] <= y_up[index + 1]
                and velocity[index - 1] < 0
                and velocity[index + 1] > 0
            ):
                if not indices or index - indices[-1] > 1:
                    indices.append(index)
        return indices

    def calculate(self) -> dict[str, Any]:
        """Calculate fitted motion, gravity, bounce, and fit-quality metrics."""
        window = self._window_size(len(self.times))
        y_up = -self.y_pixels
        smooth_x = savgol_filter(self.x_pixels, window, 2)
        smooth_y = savgol_filter(y_up, window, 2)
        smooth_velocity_y = np.gradient(smooth_y, self.times)
        bounces = self._bounce_indices(smooth_y, self.times)
        warnings: list[str] = []

        first_end = bounces[0] + 1 if bounces else len(self.times)
        if first_end < 5:
            warnings.append("The first flight segment is short; fit confidence may be low.")
            first_end = len(self.times)
        fit_times = self.times[:first_end]
        fit_x = smooth_x[:first_end]
        fit_y = smooth_y[:first_end]
        if len(fit_times) < 3:
            raise ValueError("The first flight segment has too few points to fit.")

        x_coefficients = np.polyfit(fit_times, fit_x, 1)
        y_coefficients = np.polyfit(fit_times, fit_y, 2)
        x_fit = np.polyval(x_coefficients, fit_times)
        y_fit = np.polyval(y_coefficients, fit_times)
        fit_r2 = min(
            self._r_squared(fit_x, x_fit), self._r_squared(fit_y, y_fit)
        )

        vx_pixels = float(x_coefficients[0])
        vy_pixels = float(y_coefficients[1] + 2 * y_coefficients[0] * fit_times[0])
        pixel_acceleration = float(2 * y_coefficients[0])
        if pixel_acceleration >= 0:
            warnings.append(
                "The fitted vertical acceleration is not downward in y-up coordinates."
            )
        pixel_gravity = abs(pixel_acceleration)
        if pixel_gravity <= np.finfo(float).eps:
            raise ValueError("Unable to estimate gravity from the trajectory.")

        if self.meters_per_pixel is None:
            scale = 9.81 / pixel_gravity
            scale_source = "assumed_g"
            estimated_gravity = 9.81
            warnings.append(
                "estimated_gravity is NOT an independent measurement because "
                "g=9.81 was assumed to derive meters_per_pixel."
            )
        else:
            scale = self.meters_per_pixel
            scale_source = "user"
            estimated_gravity = pixel_gravity * scale

        if fit_r2 < 0.9:
            warnings.append(f"Low trajectory fit quality (R²={fit_r2:.3f}).")

        vx = vx_pixels * scale
        vy = vy_pixels * scale
        initial_velocity = math.hypot(vx, vy)
        launch_angle = math.degrees(math.atan2(max(0.0, vy), abs(vx)))
        restitution: float | None = None
        if bounces:
            bounce_speeds: list[float] = []
            for bounce in bounces:
                before = abs(float(smooth_velocity_y[bounce - 1]))
                after = abs(float(smooth_velocity_y[bounce + 1]))
                if before > np.finfo(float).eps:
                    bounce_speeds.append(after / before)
            if bounce_speeds:
                restitution = float(np.median(bounce_speeds))
            else:
                warnings.append("Could not estimate restitution at the detected bounce.")

        return {
            "initial_velocity": round(initial_velocity, 3),
            "launch_angle": round(min(90.0, max(0.0, launch_angle)), 3),
            "estimated_gravity": round(estimated_gravity, 3),
            "meters_per_pixel": round(scale, 8),
            "scale_source": scale_source,
            "num_bounces": len(bounces),
            "restitution": None if restitution is None else round(restitution, 3),
            "fit_r2": round(fit_r2, 4),
            "warnings": warnings,
        }


if __name__ == "__main__":
    from vision_engine import VisionTracker

    video = Path(__file__).resolve().parent / "test_video.mp4"
    tracker = VisionTracker()
    physics = PhysicsCalculator(tracker.track(video)).calculate()
    print(physics)