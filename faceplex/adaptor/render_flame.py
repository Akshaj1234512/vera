"""Render two FLAME mesh sequences on a fixed CPU OpenGL camera."""

import argparse
from pathlib import Path
import subprocess

import mujoco
import numpy as np
from OpenGL import GL


def render(vertices, faces, base, size):
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    light = normals @ np.array([-.25, .5, .83], np.float32)
    shading = (.56 + .44 * np.maximum(light, 0))[:, None, None]
    colors = np.ascontiguousarray(np.clip(base * shading, 0, 255), dtype=np.uint8)
    GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
    GL.glVertexPointer(3, GL.GL_FLOAT, 0, np.ascontiguousarray(triangles, dtype=np.float32))
    GL.glColorPointer(3, GL.GL_UNSIGNED_BYTE, 0, colors)
    GL.glDrawArrays(GL.GL_TRIANGLES, 0, len(faces) * 3)
    return np.frombuffer(GL.glReadPixels(0, 0, size, size, GL.GL_RGB, GL.GL_UNSIGNED_BYTE),
                         np.uint8).reshape(size, size, 3)[::-1]


def record(paths, output, size, *, mouth_closeup=False):
    data = []
    for path in paths:
        with np.load(path, allow_pickle=False) as mesh:
            faces = mesh["faces"]
            colors = (mesh["colors"] if "colors" in mesh.files else
                      np.tile([142, 179, 247], (mesh["vertices"].shape[1], 1)))
            data.append((mesh["vertices"], faces, colors[faces], int(mesh["fps"])))
    frame_count = len(data[0][0])
    fps = data[0][3]
    if any(len(item[0]) != frame_count or item[3] != fps for item in data):
        raise ValueError("Meshes must use the same frame count and FPS")
    output.parent.mkdir(parents=True, exist_ok=True)
    context = mujoco.GLContext(size, size)
    context.make_current()
    try:
        framebuffer = GL.glGenFramebuffers(1)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, framebuffer)
        buffers = GL.glGenRenderbuffers(2)
        for buf, attachment, pixel_format in zip(buffers, (GL.GL_COLOR_ATTACHMENT0, GL.GL_DEPTH_ATTACHMENT),
                                                  (GL.GL_RGBA8, GL.GL_DEPTH_COMPONENT24)):
            GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, int(buf))
            GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, pixel_format, size, size)
            GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, attachment, GL.GL_RENDERBUFFER, int(buf))
        if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("Could not initialize the offscreen FLAME surface")
        GL.glViewport(0, 0, size, size)
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadIdentity()
        if mouth_closeup:
            GL.glOrtho(-.072, .072, -.120, .024, -1, 1)
        else:
            GL.glOrtho(-.169, .169, -.210, .128, -1, 1)
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glLoadIdentity()
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
        GL.glEnableClientState(GL.GL_COLOR_ARRAY)
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
        GL.glClearColor(.13, .17, .23, 1)
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
               f"{size * len(paths)}x{size}", "-r", str(fps), "-i", "pipe:0", "-an",
               "-c:v", "libx264", "-threads", "4", "-pix_fmt", "yuv420p", str(output)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            for i in range(frame_count):
                images = [render(vertices[i], faces, colors, size) for vertices, faces, colors, _ in data]
                encoder.stdin.write(np.concatenate(images, axis=1).tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg failed to encode the FLAME render")
    finally:
        context.free()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--size", default=360, type=int)
    args = parser.parse_args()
    record(args.mesh, args.output, args.size)


if __name__ == "__main__":
    main()
