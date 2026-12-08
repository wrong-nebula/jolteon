/**
 * JOLTEON — 60 FPS CARBON-OBSIDIAN OPENMONO SHOWCASE ENGINE
 * Matte Carbon-Obsidian (#090b0f) · Razor-Sharp 1px Hairlines · Emerald Mint (#6ee79c) & Amber Gold (#f5b84c)
 * Crafted with Emil Kowalski Design Engineering (custom cubic-beziers, analytical springs,
 * never-from-scale-0 entrances, origin-aware popovers, <300ms UI choreography) &
 * Disney's 12 Principles of Animation (anticipation, volume-preserving squash & stretch,
 * arcs, overlapping follow-through, ambient breathing secondary action, slow-in/slow-out).
 */
(function (global) {
  "use strict";

  const ST = {
    bg:          "#090b0f",
    cardBg:      "#0e1218",
    cardBgDeep:  "#0b0e14",
    hairline:    "#1e2532",
    hairlineHi:  "#2b3547",
    trackBg:     "#161b24",
    ink:         "#f2f5fa",
    inkMid:      "#9ca6b8",
    muted:       "#5e687a",
    mint:        "#6ee79c",
    mintStrong:  "#4ade80",
    mintDeep:    "#2c7a4b",
    gold:        "#f5b84c",
    amber:       "#e9a23b",
    slate:       "#646f82",
    slateDim:    "#4a5364",
    blue:        "#7698fa",
    cyan:        "#4cc9d8",
    lavender:    "#a78bfa",
    peach:       "#f08c68",
    red:         "#f07178",
  };

  const CONFETTI_COLORS = [ST.mint, ST.gold, ST.cyan, ST.lavender, ST.peach, ST.blue, "#e2e8f0"];

  const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
  const lerp = (a, b, t) => a + (b - a) * t;
  const rgba = (hex, a) => {
    const h = hex.replace("#", "");
    return `rgba(${parseInt(h.slice(0,2),16)},${parseInt(h.slice(2,4),16)},${parseInt(h.slice(4,6),16)},${clamp(a,0,1).toFixed(3)})`;
  };

  // ── Exact Cubic-Bezier Solver (Emil Kowalski custom motion curves) ──────────
  function makeCubicBezier(x1, y1, x2, y2) {
    const cx = 3 * x1, bx = 3 * (x2 - x1) - cx, ax = 1 - cx - bx;
    const cy = 3 * y1, by = 3 * (y2 - y1) - cy, ay = 1 - cy - by;
    const sampleX = (t) => ((ax * t + bx) * t + cx) * t;
    const sampleY = (t) => ((ay * t + by) * t + cy) * t;
    const sampleDX = (t) => (3 * ax * t + 2 * bx) * t + cx;
    return function (x) {
      if (x <= 0) return 0;
      if (x >= 1) return 1;
      let t = x;
      for (let i = 0; i < 6; i++) {
        const dx = sampleDX(t);
        if (Math.abs(dx) < 1e-6) break;
        t -= (sampleX(t) - x) / dx;
        t = clamp(t, 0, 1);
      }
      return sampleY(t);
    };
  }

  const easeOutEmil   = makeCubicBezier(0.23, 1.0, 0.32, 1.0);
  const easeInOutEmil = makeCubicBezier(0.77, 0.0, 0.175, 1.0);
  const easeDrawer    = makeCubicBezier(0.32, 0.72, 0.0, 1.0);

  function spring(t, stiffness, damping, mass) {
    if (t <= 0) return 0;
    const m = mass || 1.0;
    const k = stiffness || 280;
    const c = damping || 20;
    const wn = Math.sqrt(k / m);
    const zeta = c / (2 * Math.sqrt(k * m));
    if (zeta < 1) {
      const wd = wn * Math.sqrt(1 - zeta * zeta);
      const decay = Math.exp(-zeta * wn * t);
      return 1 - decay * (Math.cos(wd * t) + (zeta * wn / wd) * Math.sin(wd * t));
    }
    const decay = Math.exp(-wn * t);
    return 1 - decay * (1 + wn * t);
  }

  function computeJumpKinematics(localT, reacts, arcDir) {
    let dy = 0, dx = 0, sx = 1, sy = 1, rot = 0;
    const antDur = 0.115;
    const airDur = 0.36;
    const landDur = 0.24;

    for (const rt of reacts) {
      const dt = localT - (rt - antDur);
      if (dt < 0 || dt > antDur + airDur + landDur) continue;

      if (dt < antDur) {
        const u = easeInOutEmil(dt / antDur);
        const s = Math.sin(u * Math.PI * 0.5);
        dy += 9.5 * s;
        sy *= (1 - 0.16 * s);
        sx *= 1 / (1 - 0.16 * s);
        rot -= 0.06 * s * (arcDir || 1);
      } else if (dt < antDur + airDur) {
        const u = (dt - antDur) / airDur;
        const arc = 4 * u * (1 - u);
        dy -= 44 * arc;
        dx += Math.sin(u * Math.PI) * 9 * (arcDir || 1);
        const speedStretch = Math.abs(1 - 2 * u);
        const stretchAmt = 1 + 0.19 * speedStretch - 0.04 * arc;
        sy *= stretchAmt;
        sx *= 1 / stretchAmt;
        rot += (0.5 - u) * 0.22 * (arcDir || 1);
      } else {
        const u = (dt - antDur - airDur) / landDur;
        const damp = Math.exp(-u * 6.5);
        const squash = -Math.sin(u * Math.PI * 2.1) * 0.21 * damp;
        const landSy = 1 + squash;
        sy *= landSy;
        sx *= 1 / landSy;
        dy += Math.max(0, -squash) * 26;
        rot -= squash * 0.24 * (arcDir || 1);
      }
    }
    return { dy, dx, sx, sy, rot };
  }

  function tFrac_wait(raceT, targetSec) {
    return raceT < targetSec;
  }

  class JolteonCyclo60sEngine {
    constructor(prism, schedule, images, sequences) {
      this.prism = prism;
      this.schedule = schedule;
      this.images = images || {};
      this.sequences = sequences || {};
    }

    font(w, sz) {
      return `${w} ${sz}px 'OpenMono', ui-monospace, Menlo, monospace`;
    }

    pingPongU(u) {
      const x = clamp(u, 0, 1);
      if (x <= 0.68) {
        return easeInOutEmil(x / 0.68);
      }
      return 1.0 - 0.30 * easeInOutEmil((x - 0.68) / 0.32);
    }

    applyEmilEnter(ctx, cx, cy, localT, delay, dur, slideY, startScale) {
      const dt = localT - (delay || 0);
      if (dt <= 0) {
        ctx.globalAlpha = 0;
        return false;
      }
      const u = clamp(dt / (dur || 0.26), 0, 1);
      const e = easeOutEmil(u);
      const alpha = easeOutEmil(clamp(u / 0.65, 0, 1));
      const sc = lerp(startScale || 0.94, 1.0, e);
      const dy = lerp(slideY !== undefined ? slideY : 14, 0, e);
      ctx.globalAlpha *= alpha;
      ctx.translate(cx, cy + dy);
      ctx.scale(sc, sc);
      ctx.translate(-cx, -cy);
      return true;
    }

    rr(ctx, x, y, w, h, r) {
      const k = Math.min(r, w * 0.5, h * 0.5);
      ctx.beginPath();
      ctx.moveTo(x + k, y);
      ctx.arcTo(x + w, y, x + w, y + h, k);
      ctx.arcTo(x + w, y + h, x, y + h, k);
      ctx.arcTo(x, y + h, x, y, k);
      ctx.arcTo(x, y, x + w, y, k);
      ctx.closePath();
    }

    // Matte Carbon-Obsidian precision card with razor-sharp 1px hairline border!
    drawCard(ctx, x, y, w, h, alpha, borderCol) {
      ctx.save();
      if (alpha !== undefined) ctx.globalAlpha *= clamp(alpha, 0, 1);
      ctx.save();
      ctx.shadowColor = "rgba(0, 0, 0, 0.55)";
      ctx.shadowBlur = 32;
      ctx.shadowOffsetY = 12;
      this.rr(ctx, x, y, w, h, 16);
      ctx.fillStyle = ST.cardBg;
      ctx.fill();
      ctx.restore();
      this.rr(ctx, x, y, w, h, 16);
      ctx.strokeStyle = borderCol || ST.hairline;
      ctx.lineWidth = borderCol ? 1.5 : 1.25;
      ctx.stroke();
      ctx.restore();
    }

    // Signature Carbon-Obsidian Eyebrow Pill + Right Tech Meta (exact BoneDry header language!)
    drawHeader(ctx, W, eyebrow, rightMeta, accent, localT) {
      const col = accent || ST.mint;
      ctx.save();
      if (localT !== undefined) {
        const u = clamp(localT / 0.24, 0, 1);
        const e = easeDrawer(u);
        ctx.globalAlpha *= easeOutEmil(clamp(u / 0.65, 0, 1));
        ctx.translate(0, lerp(-8, 0, e));
      }
      ctx.font = this.font(700, 15.5);
      const tw = ctx.measureText(eyebrow).width;
      const pw = tw + 34, ph = 38;
      this.rr(ctx, 64, 48, pw, ph, 10);
      ctx.fillStyle = rgba(col, 0.09);
      ctx.fill();
      ctx.strokeStyle = rgba(col, 0.34);
      ctx.lineWidth = 1.25;
      ctx.stroke();

      ctx.fillStyle = col;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(eyebrow, 64 + 17, 48 + ph * 0.5 + 0.5);

      if (rightMeta) {
        ctx.font = this.font(500, 14.5);
        ctx.fillStyle = ST.muted;
        ctx.textAlign = "right";
        ctx.fillText(rightMeta, W - 64, 48 + ph * 0.5 + 0.5);
      }
      ctx.restore();
    }

    // Centered sleek mono pill header (for symmetrical cuts 5 & 6)
    drawCenterHeader(ctx, W, eyebrow, accent, localT) {
      const col = accent || ST.mint;
      ctx.save();
      if (localT !== undefined) {
        const u = clamp(localT / 0.24, 0, 1);
        const e = easeDrawer(u);
        ctx.globalAlpha *= easeOutEmil(clamp(u / 0.65, 0, 1));
        ctx.translate(0, lerp(-8, 0, e));
      }
      ctx.font = this.font(700, 15.5);
      const tw = ctx.measureText(eyebrow).width;
      const pw = tw + 38, ph = 38;
      const px = W * 0.5 - pw * 0.5;
      this.rr(ctx, px, 48, pw, ph, 10);
      ctx.fillStyle = rgba(col, 0.09);
      ctx.fill();
      ctx.strokeStyle = rgba(col, 0.34);
      ctx.lineWidth = 1.25;
      ctx.stroke();

      ctx.fillStyle = col;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(eyebrow, W * 0.5, 48 + ph * 0.5 + 0.5);
      ctx.restore();
    }

    drawOrbitCard(ctx, seqKey, fallbackKey, uBeat, x, y, w, h, radius, shadowAlpha) {
      const seq = this.sequences[seqKey];
      const u = this.pingPongU(uBeat);
      let im0 = null, im1 = null, frac = 0;
      if (seq && seq.length > 0) {
        const fPos = u * (seq.length - 1);
        const i0 = Math.min(seq.length - 1, Math.max(0, Math.floor(fPos)));
        const i1 = Math.min(seq.length - 1, i0 + 1);
        im0 = seq[i0];
        im1 = seq[i1];
        frac = fPos - i0;
      }
      if (!im0) im0 = this.images[fallbackKey];

      ctx.save();
      ctx.shadowColor = `rgba(0, 0, 0, ${shadowAlpha !== undefined ? shadowAlpha : 0.55})`;
      ctx.shadowBlur = 36;
      ctx.shadowOffsetY = 14;
      this.rr(ctx, x, y, w, h, radius || 16);
      ctx.fillStyle = "#0c0f15";
      ctx.fill();
      ctx.restore();

      if (!im0) return;
      ctx.save();
      this.rr(ctx, x, y, w, h, radius || 16);
      ctx.clip();

      const baseZoom = seqKey === "studio_orbit" ? 1.18 : 1.0;
      const breathZoom = baseZoom * (1.0 + 0.008 * Math.sin(clamp(uBeat, 0, 1) * Math.PI));

      const drawIm = (im, alpha) => {
        if (!im || alpha <= 0.004) return;
        const sw = im.naturalWidth || im.width;
        const sh = im.naturalHeight || im.height;
        const sc = Math.max(w / sw, h / sh) * breathZoom;
        const dw = sw * sc, dh = sh * sc;
        ctx.save();
        ctx.globalAlpha *= alpha;
        ctx.drawImage(im, x + (w - dw) * 0.5, y + (h - dh) * 0.5, dw, dh);
        ctx.restore();
      };

      drawIm(im0, 1.0);
      if (im1 && im1 !== im0 && frac > 0.008) {
        drawIm(im1, frac);
      }
      ctx.restore();

      ctx.save();
      this.rr(ctx, x, y, w, h, radius || 16);
      ctx.strokeStyle = ST.hairlineHi;
      ctx.lineWidth = 1.25;
      ctx.stroke();
      ctx.restore();
    }

    drawImageCard(ctx, key, x, y, w, h, radius, shadowAlpha) {
      const im = this.images[key];
      ctx.save();
      ctx.shadowColor = `rgba(0, 0, 0, ${shadowAlpha !== undefined ? shadowAlpha : 0.50})`;
      ctx.shadowBlur = 32;
      ctx.shadowOffsetY = 12;
      this.rr(ctx, x, y, w, h, radius || 16);
      ctx.fillStyle = "#0c0f15";
      ctx.fill();
      ctx.restore();

      if (!im) return;
      ctx.save();
      this.rr(ctx, x, y, w, h, radius || 16);
      ctx.clip();
      const sw = im.naturalWidth || im.width;
      const sh = im.naturalHeight || im.height;
      const sc = Math.max(w / sw, h / sh);
      const dw = sw * sc, dh = sh * sc;
      ctx.drawImage(im, x + (w - dw) * 0.5, y + (h - dh) * 0.5, dw, dh);
      ctx.restore();

      ctx.save();
      this.rr(ctx, x, y, w, h, radius || 16);
      ctx.strokeStyle = ST.hairlineHi;
      ctx.lineWidth = 1.25;
      ctx.stroke();
      ctx.restore();
    }

    // Dark-Glass Origin-Aware Popover Bubble (Emil Kowalski) + 55ms Disney Follow-Through!
    drawBubble(ctx, x, y, text, accent, showT, localT, align, reactAt, arcDir) {
      const dt = localT - showT;
      if (dt < 0) return;
      const sp = spring(dt, 380, 21, 1.0);
      const sc = lerp(0.90, 1.0, sp);
      const a = easeOutEmil(clamp(dt / 0.14, 0, 1));

      let lagDy = 0, lagDx = 0;
      if (reactAt) {
        const reacts = Array.isArray(reactAt) ? reactAt : [reactAt];
        const k = computeJumpKinematics(localT - 0.055, reacts, arcDir || 1);
        lagDy = k.dy * 0.42;
        lagDx = k.dx * 0.35;
      }
      const bob = Math.sin(localT * 3.4 + x * 0.025) * 2.2;
      const col = accent || ST.mint;

      ctx.save();
      ctx.globalAlpha *= a;
      ctx.font = this.font(700, 14);
      const tw = ctx.measureText(text).width;
      const bw = tw + 28;
      const bh = 36;
      const ax = x + lagDx;
      const ay = y + bob + lagDy;
      const bx = align === "left" ? ax - 18 : (align === "right" ? ax - bw + 18 : ax - bw * 0.5);
      const by = ay - bh;

      ctx.translate(ax, ay + 8);
      ctx.scale(sc, sc);
      ctx.translate(-ax, -(ay + 8));

      ctx.save();
      ctx.shadowColor = "rgba(0, 0, 0, 0.55)";
      ctx.shadowBlur = 18;
      ctx.shadowOffsetY = 6;
      this.rr(ctx, bx, by, bw, bh, 12);
      ctx.fillStyle = "#121721";
      ctx.fill();
      ctx.restore();

      this.rr(ctx, bx, by, bw, bh, 12);
      ctx.strokeStyle = rgba(col, 0.65);
      ctx.lineWidth = 1.5;
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(ax - 6, by + bh - 1);
      ctx.lineTo(ax + 6, by + bh - 1);
      ctx.lineTo(ax, by + bh + 8);
      ctx.closePath();
      ctx.fillStyle = "#121721";
      ctx.fill();
      ctx.beginPath();
      ctx.moveTo(ax - 6, by + bh);
      ctx.lineTo(ax, by + bh + 8);
      ctx.lineTo(ax + 6, by + bh);
      ctx.strokeStyle = rgba(col, 0.65);
      ctx.lineWidth = 1.5;
      ctx.stroke();

      ctx.fillStyle = col;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(text, bx + bw * 0.5, by + bh * 0.5 + 0.5);
      ctx.restore();
    }

    drawConfetti(ctx, ox, oy, burstT, localT, count, spread) {
      const dt = localT - burstT;
      if (dt < 0 || dt > 2.0) return;
      const u = dt / 2.0;
      const alpha = 1.0 - easeInOutEmil(clamp((u - 0.62) / 0.38, 0, 1));
      ctx.save();
      ctx.globalAlpha *= alpha;
      const n = count || 24;
      const drag = 2.1;
      const dragInt = (1 - Math.exp(-drag * dt)) / drag;
      for (let i = 0; i < n; i++) {
        const seed = (i * 1.6180339) % 1.0;
        const ang = -Math.PI * 0.94 + (i / Math.max(1, n - 1)) * Math.PI * 0.88 + (seed - 0.5) * 0.24;
        const spd = (spread || 220) * (0.65 + 0.65 * ((i * 7 % 11) / 10));
        const sway = Math.sin(dt * (5.2 + (i % 4)) + i) * 14 * dt;
        const px = ox + Math.cos(ang) * spd * dragInt + sway;
        const py = oy + Math.sin(ang) * spd * dragInt + 165 * dt * dt;
        const rot = dt * (4.5 + (i % 5) * 2.0) + i;
        const flutter = Math.max(0.22, Math.abs(Math.cos(dt * (7 + (i % 4) * 2) + i * 1.3)));
        ctx.save();
        ctx.translate(px, py);
        ctx.rotate(rot);
        ctx.scale(1.0, flutter);
        ctx.fillStyle = CONFETTI_COLORS[i % CONFETTI_COLORS.length];
        if (i % 3 === 0) {
          ctx.beginPath();
          ctx.arc(0, 0, 4.2, 0, Math.PI * 2);
          ctx.fill();
        } else {
          ctx.fillRect(-5.6, -2.5, 11.2, 5.0);
        }
        ctx.restore();
      }
      ctx.restore();
    }

    drawSpinner(ctx, cx, cy, r, t, col) {
      ctx.save();
      ctx.strokeStyle = rgba(col, 0.22);
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.stroke();
      ctx.strokeStyle = col;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.arc(cx, cy, r, t * 9.5, t * 9.5 + Math.PI * 1.18);
      ctx.stroke();
      ctx.restore();
    }

    // Subtle colored ground reflection glow on the obsidian stage!
    drawGroundShadow(ctx, x, y, rx, ry, alpha, bodyHex) {
      ctx.save();
      const tint = bodyHex || "#6ee79c";
      const g = ctx.createRadialGradient(x, y, rx * 0.08, x, y, rx);
      g.addColorStop(0, rgba(tint, 0.22 * alpha));
      g.addColorStop(0.55, rgba(tint, 0.06 * alpha));
      g.addColorStop(1, "rgba(0, 0, 0, 0)");
      ctx.translate(x, y);
      ctx.scale(1.0, ry / rx);
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(0, 0, rx, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    drawCycloSprite(ctx, x, y, sc, localT, segDur, opts, P) {
      const o = opts || {};
      const enterAt = o.enterAt !== undefined ? o.enterAt : 0.06;
      const enterDur = o.enterDur || 0.28;
      const exitAt = o.exitAt !== undefined ? o.exitAt : (segDur - 0.14);
      const exitDur = o.exitDur || 0.14;
      if (localT < enterAt - 0.01 || localT > exitAt + exitDur + 0.01) return;

      let alpha = 1.0, sx = 1.0, sy = 1.0, dx = 0.0, dy = 0.0, rot = o.tilt || 0.0;

      if (localT < enterAt + enterDur + 0.18) {
        const dt = Math.max(0, localT - enterAt);
        const sp = spring(dt, 310, 19, 1.0);
        alpha = easeOutEmil(clamp(dt / 0.14, 0, 1));
        const scEnter = lerp(0.90, 1.0, clamp(sp, 0, 1.15));
        const stretch = Math.sin(clamp(dt / enterDur, 0, 1) * Math.PI) * 0.14;
        sy *= scEnter * (1 + stretch);
        sx *= scEnter / (1 + stretch);
        dy += (1 - easeOutEmil(clamp(dt / enterDur, 0, 1))) * 22;
      }
      if (localT > exitAt) {
        const u = clamp((localT - exitAt) / exitDur, 0, 1);
        alpha *= (1 - easeOutEmil(u));
      }

      const phase = x * 0.019;
      if (o.wobble) {
        const tap = Math.sin(localT * 8.4 + phase);
        rot += tap * 0.085;
        const sq = 1 + Math.abs(tap) * 0.045;
        sx *= sq;
        sy /= sq;
        dy += Math.abs(tap) * 3.0;
      } else {
        const breath = Math.sin(localT * 3.4 + phase);
        const bSy = 1 + breath * 0.028;
        sy *= bSy;
        sx /= bSy;
        dy += Math.sin(localT * 3.4 + phase - 0.6) * 3.2;
        rot += Math.sin(localT * 1.7 + phase) * 0.025;
      }

      const reacts = o.reactAt ? (Array.isArray(o.reactAt) ? o.reactAt : [o.reactAt]) : [];
      if (reacts.length > 0) {
        const k = computeJumpKinematics(localT, reacts, o.arcDir || 1);
        dy += k.dy;
        dx += k.dx;
        sx *= k.sx;
        sy *= k.sy;
        rot += k.rot;
      }

      const lift = clamp(-dy / 44.0, 0, 1);
      const squashSpread = clamp(sx, 0.85, 1.25);
      this.drawGroundShadow(
        ctx,
        x + dx,
        y + 48 * sc,
        62 * sc * squashSpread * (1 - 0.22 * lift),
        15 * sc * (1 - 0.16 * lift),
        alpha * (1 - 0.30 * lift),
        o.body
      );

      ctx.save();
      ctx.globalAlpha *= clamp(alpha, 0, 1);
      ctx.translate(x + dx, y + dy);
      ctx.rotate(rot);
      ctx.scale(sx, sy);
      this.prism.drawTexelSprite(ctx, 0, 0, sc, localT, Object.assign({}, o, {
        enterDelay: 0.0, tilt: 0.0, softShading: true, blindfold: false,
      }), P);
      ctx.restore();
    }

    drawRenderPill(ctx, x, y, lbl, col) {
      ctx.font = this.font(700, 13.5);
      const tw = ctx.measureText(lbl).width + 28;
      this.rr(ctx, x, y, tw, 34, 9);
      ctx.fillStyle = "rgba(9, 11, 15, 0.84)";
      ctx.fill();
      ctx.strokeStyle = rgba(col, 0.55); ctx.lineWidth = 1.25; ctx.stroke();
      ctx.fillStyle = col; ctx.textAlign = "left"; ctx.textBaseline = "middle";
      ctx.fillText(lbl, x + 14, y + 17.5);
    }

    drawProgressStrip(ctx, W, H, t, totalDur) {
      const frac = clamp(t / Math.max(totalDur, 0.01), 0, 1);
      ctx.fillStyle = ST.trackBg;
      ctx.fillRect(0, H - 4, W, 4);
      ctx.fillStyle = ST.mint;
      ctx.fillRect(0, H - 4, W * frac, 4);
    }

    // ─────────────────────────────────────────────────────────────────────────
    // CUT 1: INSTANT COLD START (Jolteon CPU vs Chrome & Blender)
    // ─────────────────────────────────────────────────────────────────────────
    drawCut1(ctx, W, H, localT, dur, P) {
      this.drawHeader(ctx, W, "INSTANT COLD START // ~1 MB RUST · 0.35 s", "APPLE M1  ·  MACOS ARM64  ·  ZERO RUST DEPS", ST.mint, localT);

      const cx = 64, cy = 118, cw = 720, ch = 556;
      const raceT = Math.max(0, localT - 0.5);
      const winDt = raceT - 0.348;
      let winRecoil = 1.0;
      if (winDt > 0 && winDt < 0.28) {
        winRecoil = 1.0 + Math.sin((winDt / 0.28) * Math.PI) * 0.008;
      }

      ctx.save();
      if (this.applyEmilEnter(ctx, cx + cw * 0.5, cy + ch * 0.5, localT, 0.04, 0.26, 14, 0.95)) {
        this.drawCard(ctx, cx, cy, cw, ch);

        ctx.font = this.font(700, 17);
        ctx.fillStyle = ST.ink;
        ctx.textAlign = "left";
        ctx.textBaseline = "alphabetic";
        ctx.fillText("LIVE 1× COLD-START RACE", cx + 32, cy + 44);

        this.rr(ctx, cx + cw - 156, cy + 22, 124, 30, 8);
        ctx.fillStyle = rgba(ST.mint, 0.10);
        ctx.fill();
        ctx.strokeStyle = rgba(ST.mint, 0.32);
        ctx.lineWidth = 1.1;
        ctx.stroke();
        ctx.font = this.font(700, 13);
        ctx.fillStyle = ST.mint;
        ctx.textAlign = "center";
        ctx.fillText("CPU · 0 DEPS", cx + cw - 94, cy + 41);

        ctx.strokeStyle = ST.hairline;
        ctx.beginPath(); ctx.moveTo(cx + 32, cy + 68); ctx.lineTo(cx + cw - 32, cy + 68); ctx.stroke();

        const jFrac = clamp(raceT / 0.348, 0, 1);
        const tFrac = clamp(raceT / 3.315, 0, 1);
        const bFrac = clamp(raceT / 5.308, 0, 1);

        const bars = [
          { name: "Jolteon (1 MB Rust · CPU)", frac: jFrac, col: ST.mint, txtCol: ST.mint, sub: jFrac >= 1 ? "DONE · 0.35 s" : `${Math.round(raceT * 1000)} ms`, badge: "FINISHED IN 0.35 s", isWin: true },
          { name: "Three.js (Headless Chrome)", frac: tFrac, col: ST.slate, txtCol: ST.inkMid, sub: tFrac >= 1 ? "DONE" : "booting...", badge: "Headless Chrome startup", isWin: false },
          { name: "Blender (Desktop App)", frac: bFrac, col: ST.slateDim, txtCol: ST.muted, sub: bFrac >= 1 ? "DONE" : "loading...", badge: "Full desktop app boot", isWin: false },
        ];

        let by = cy + 114;
        for (const b of bars) {
          ctx.save();
          if (b.isWin && winRecoil !== 1.0) {
            ctx.translate(cx + cw * 0.5, by + 30);
            ctx.scale(winRecoil, winRecoil);
            ctx.translate(-(cx + cw * 0.5), -(by + 30));
          }
          ctx.textAlign = "left";
          ctx.font = this.font(700, 16);
          ctx.fillStyle = b.isWin ? ST.ink : ST.inkMid;
          ctx.fillText(b.name, cx + 32, by);

          ctx.textAlign = "right";
          ctx.font = this.font(700, 15.5);
          ctx.fillStyle = b.txtCol;
          ctx.fillText(b.sub, cx + cw - 32, by);
          if (b.frac < 1 && !b.isWin) {
            this.drawSpinner(ctx, cx + cw - 146, by - 5, 6.5, localT, b.col);
          }

          const bx = cx + 32, bw = cw - 64;
          this.rr(ctx, bx, by + 16, bw, 30, 8);
          ctx.fillStyle = ST.trackBg;
          ctx.fill();
          const fw = Math.max(22, bw * b.frac);
          this.rr(ctx, bx, by + 16, fw, 30, 8);
          ctx.fillStyle = b.col;
          ctx.fill();

          if (b.frac >= 0.85) {
            const ba = easeOutEmil(clamp((b.frac - 0.85) / 0.15, 0, 1));
            ctx.save();
            ctx.globalAlpha *= ba;
            ctx.textAlign = "left";
            ctx.font = this.font(700, 12.5);
            ctx.fillStyle = b.isWin ? "#07150d" : ST.ink;
            ctx.fillText(b.badge, bx + 14, by + 35);
            ctx.restore();
          }
          ctx.restore();
          by += 116;
        }

        ctx.strokeStyle = ST.hairline;
        ctx.beginPath(); ctx.moveTo(cx + 32, cy + 456); ctx.lineTo(cx + cw - 32, cy + 456); ctx.stroke();
        ctx.textAlign = "left"; ctx.font = this.font(500, 15); ctx.fillStyle = ST.inkMid;
        ctx.fillText("Cold-start 3D shot — zero heavy app boot.", cx + 32, cy + 506);
      }
      ctx.restore();

      const rx = 840, ry = 118, rw = 1016, rh = 796;
      const uBeat = clamp(localT / Math.max(0.1, dur), 0, 1);
      ctx.save();
      if (this.applyEmilEnter(ctx, rx + rw * 0.5, ry + rh * 0.5, localT, 0.08, 0.28, 16, 0.95)) {
        this.drawOrbitCard(ctx, "exeter_dolly", "exeter_hero", uBeat, rx, ry, rw, rh, 16, 0.55);
        this.drawRenderPill(ctx, rx + 22, ry + rh - 54, "EXETER LIBRARY · JOLTEON LIVE METAL 3", ST.mint);
      }
      ctx.restore();

      const dropReacts = [0.88, 2.55, 5.4];
      this.drawConfetti(ctx, 180, 855, 0.88, localT, 26, 210);
      this.drawCycloSprite(ctx, 180, 905, 1.10, localT, dur, {
        shape: "drop", body: "#4cc9d8", mood: "happy", enterAt: 0.06, reactAt: dropReacts, arcDir: 1,
      }, P);
      this.drawBubble(ctx, 180, 818, "Done!", ST.mint, 0.88, localT, "center", dropReacts, 1);

      this.drawCycloSprite(ctx, 430, 912, 1.02, localT, dur, {
        shape: "pill", body: "#f08c68", mood: "curious", enterAt: 0.12, wobble: tFrac_wait(raceT, 3.315), reactAt: [3.85], arcDir: -1,
      }, P);
      this.drawBubble(ctx, 430, 825, raceT >= 3.315 ? "Finally!" : "Still booting...", ST.gold, 1.10, localT, "center", [3.85], -1);

      this.drawCycloSprite(ctx, 665, 912, 1.02, localT, dur, {
        shape: "triangle", body: "#e8be56", mood: "curious", enterAt: 0.18, wobble: tFrac_wait(raceT, 5.308), reactAt: [5.85], arcDir: 1,
      }, P);
      this.drawBubble(ctx, 665, 825, raceT >= 5.308 ? "Phew!" : "Still loading...", ST.inkMid, 1.55, localT, "center", [5.85], 1);
    }

    // ─────────────────────────────────────────────────────────────────────────
    // CUT 2: BUILT FOR AI AGENTS (6 Scene Lines + Auto Strict Checks)
    // ─────────────────────────────────────────────────────────────────────────
    drawCut2(ctx, W, H, localT, dur, P) {
      this.drawHeader(ctx, W, "BUILT FOR AI AGENTS // 6 LINES → STRICT=PASS", "AUTO-VERIFIED FRAMING  ·  EXPOSURE  ·  CLIPPING", ST.mint, localT);

      const cx = 64, cy = 118, cw = 770, ch = 604;
      ctx.save();
      if (this.applyEmilEnter(ctx, cx + cw * 0.5, cy + ch * 0.5, localT, 0.04, 0.25, 14, 0.95)) {
        this.drawCard(ctx, cx, cy, cw, ch);
        ctx.fillStyle = ST.mint;
        this.rr(ctx, cx + 28, cy + 28, 4, 24, 2); ctx.fill();
        ctx.font = this.font(700, 18.5); ctx.fillStyle = ST.ink; ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
        ctx.fillText("6 SCENE LINES  →  AUTO-VERIFIED", cx + 44, cy + 47);

        const codeLines = [
          ["01", 'gallery = import("timber_louvers.glb")', ST.cyan],
          ["02", 'sky     = env("arch_overcast", ev=0.18)', ST.ink],
          ["03", 'sun     = sun_light("rake", az=152, el=24)', ST.gold],
          ["04", "rig     = sky + sun", ST.lavender],
          ["05", "cam     = camera(fov=36, pos=(-2.8,-4.4,1.3))", ST.blue],
          ["06", 'render(engine="pt", spp=48, strict=true)', ST.mint],
        ];
        let ly = cy + 92;
        codeLines.forEach(([n, txt, col], i) => {
          const dt = localT - (0.14 + i * 0.105);
          if (dt > 0) {
            const e = easeOutEmil(clamp(dt / 0.22, 0, 1));
            const a = easeOutEmil(clamp(dt / 0.14, 0, 1));
            const dx = lerp(-12, 0, e);
            ctx.save();
            ctx.globalAlpha *= a;
            ctx.translate(dx, 0);
            this.rr(ctx, cx + 28, ly, cw - 56, 46, 9);
            ctx.fillStyle = i === 5 ? rgba(ST.mint, 0.09) : "#121721";
            ctx.fill();
            ctx.strokeStyle = i === 5 ? rgba(ST.mint, 0.45) : ST.hairline;
            ctx.lineWidth = i === 5 ? 1.5 : 1.0;
            ctx.stroke();
            ctx.font = this.font(600, 13.5); ctx.fillStyle = ST.muted; ctx.fillText(n, cx + 44, ly + 28);
            ctx.font = this.font(600, 15.5); ctx.fillStyle = col; ctx.fillText(txt, cx + 82, ly + 28);
            ctx.restore();
          }
          ly += 56;
        });

        const oy = cy + 452;
        const odt = localT - 1.18;
        if (odt > 0) {
          const sp = spring(odt, 340, 22, 1.0);
          const sc = lerp(0.94, 1.0, sp);
          const oa = easeOutEmil(clamp(odt / 0.16, 0, 1));
          ctx.save();
          ctx.globalAlpha *= oa;
          ctx.translate(cx + cw * 0.5, oy + 60);
          ctx.scale(sc, sc);
          ctx.translate(-(cx + cw * 0.5), -(oy + 60));
          this.rr(ctx, cx + 28, oy, cw - 56, 120, 12);
          ctx.fillStyle = "#08140e";
          ctx.fill();
          ctx.strokeStyle = rgba(ST.mint, 0.55);
          ctx.lineWidth = 1.5;
          ctx.stroke();

          ctx.font = this.font(700, 16.5); ctx.fillStyle = ST.mint;
          ctx.fillText("OK  ·  strict=PASS  (all checks clean)", cx + 48, oy + 36);
          ctx.font = this.font(500, 14.5); ctx.fillStyle = ST.ink;
          ctx.fillText("camera: clipped_walls=0   subject_visible=100%", cx + 48, oy + 68);
          ctx.font = this.font(500, 14.5); ctx.fillStyle = ST.inkMid;
          ctx.fillText("lighting: balanced exposure   no blown highlights", cx + 48, oy + 96);
          ctx.restore();
        }
      }
      ctx.restore();

      const rx = 876, ry = 118, rw = 980, rh = 796;
      const uBeat = clamp(localT / Math.max(0.1, dur), 0, 1);
      ctx.save();
      if (this.applyEmilEnter(ctx, rx + rw * 0.5, ry + rh * 0.5, localT, 0.08, 0.28, 16, 0.95)) {
        this.drawOrbitCard(ctx, "louvers_dolly", "louvers_hero", uBeat, rx, ry, rw, rh, 16, 0.55);
        this.drawRenderPill(ctx, rx + 22, ry + rh - 54, "TIMBER LOUVERS · STRICT=PASS", ST.mint);
        const lockU = easeOutEmil(clamp((localT - 1.15) / 0.26, 0, 1));
        const m = lerp(42, 28, lockU), cLen = 36;
        ctx.save();
        ctx.globalAlpha *= easeOutEmil(clamp((localT - 0.95) / 0.25, 0, 1));
        ctx.strokeStyle = ST.mint;
        ctx.lineWidth = 3.5;
        [[rx + m, ry + m, 1, 1], [rx + rw - m, ry + m, -1, 1], [rx + m, ry + rh - m, 1, -1], [rx + rw - m, ry + rh - m, -1, -1]].forEach(([px, py, dx, dy]) => {
          ctx.beginPath(); ctx.moveTo(px, py + dy * cLen); ctx.lineTo(px, py); ctx.lineTo(px + dx * cLen, py); ctx.stroke();
        });
        ctx.restore();
      }
      ctx.restore();

      const cloverReacts = [1.38, 3.85];
      const cloudReacts = [1.85, 4.45];
      this.drawConfetti(ctx, 250, 855, 1.38, localT, 22, 185);
      this.drawCycloSprite(ctx, 250, 910, 1.10, localT, dur, {
        shape: "clover", body: "#5ad488", mood: "happy", enterAt: 0.08, reactAt: cloverReacts, arcDir: 1,
      }, P);
      this.drawBubble(ctx, 250, 822, "Verified!", ST.mint, 1.38, localT, "center", cloverReacts, 1);

      this.drawCycloSprite(ctx, 560, 912, 1.06, localT, dur, {
        shape: "cloud", body: "#9c75ec", mood: "happy", enterAt: 0.14, reactAt: cloudReacts, arcDir: -1,
      }, P);
      this.drawBubble(ctx, 560, 822, "No clipped walls!", ST.cyan, 1.85, localT, "center", cloudReacts, -1);
    }

    // ─────────────────────────────────────────────────────────────────────────
    // CUT 3: LIVE METAL PREVIEWS & LEAN RAM
    // ─────────────────────────────────────────────────────────────────────────
    drawCut3(ctx, W, H, localT, dur, P) {
      this.drawHeader(ctx, W, "APPLE METAL GPU // >275 FPS LIVE (512px) · ~3× LESS RAM", "NATIVE METAL  vs  HEADLESS CHROME", ST.mint, localT);

      const uBeat = clamp(localT / Math.max(0.1, dur), 0, 1);
      ctx.save();
      if (this.applyEmilEnter(ctx, 120 + 395, 116 + 240, localT, 0.04, 0.26, 14, 0.95)) {
        this.drawOrbitCard(ctx, "exeter_dolly", "exeter_hero", 1.0 - uBeat * 0.85, 120, 116, 790, 480, 16, 0.55);
        this.drawRenderPill(ctx, 142, 138, "EXETER LIBRARY · LIVE METAL 3", ST.mint);
      }
      ctx.restore();

      ctx.save();
      if (this.applyEmilEnter(ctx, 1010 + 395, 116 + 240, localT, 0.10, 0.26, 14, 0.95)) {
        this.drawOrbitCard(ctx, "pavilion_dolly", "pavilion_hero", uBeat, 1010, 116, 790, 480, 16, 0.55);
        this.drawRenderPill(ctx, 1032, 138, "OCULUS PAVILION · LIVE METAL 3", ST.gold);
      }
      ctx.restore();

      const p1 = easeOutEmil(clamp((localT - 0.24) / 0.85, 0, 1));
      const p2 = easeOutEmil(clamp((localT - 0.34) / 0.85, 0, 1));
      const c1x = 240, c2x = 990, cy = 634, cw = 690, ch = 270;

      ctx.save();
      if (this.applyEmilEnter(ctx, c1x + cw * 0.5, cy + ch * 0.5, localT, 0.14, 0.26, 14, 0.95)) {
        this.drawCard(ctx, c1x, cy, cw, ch);
        ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
        ctx.font = this.font(700, 17); ctx.fillStyle = ST.ink;
        ctx.fillText("LIVE METAL PREVIEWS (512px)", c1x + 28, cy + 40);
        this.rr(ctx, c1x + cw - 150, cy + 19, 122, 28, 7);
        ctx.fillStyle = rgba(ST.mint, 0.10); ctx.fill();
        ctx.strokeStyle = rgba(ST.mint, 0.30); ctx.lineWidth = 1.0; ctx.stroke();
        ctx.font = this.font(700, 12.5); ctx.fillStyle = ST.mint; ctx.textAlign = "center";
        ctx.fillText("NO BROWSER", c1x + cw - 89, cy + 37);

        const fpsRows = [
          ["Interactive Product Assets", 311 / 320, ">300 FPS", ST.mint, p1],
          ["Complex Architectural Scenes", 276 / 320, ">275 FPS", ST.gold, p2],
        ];
        let fy = cy + 98;
        for (const [lbl, frac, val, col, prog] of fpsRows) {
          ctx.textAlign = "left"; ctx.font = this.font(600, 15.5); ctx.fillStyle = ST.inkMid; ctx.fillText(lbl, c1x + 28, fy);
          ctx.textAlign = "right"; ctx.font = this.font(700, 16); ctx.fillStyle = col; ctx.fillText(val, c1x + cw - 28, fy);
          this.rr(ctx, c1x + 28, fy + 14, cw - 56, 22, 7); ctx.fillStyle = ST.trackBg; ctx.fill();
          this.rr(ctx, c1x + 28, fy + 14, Math.max(20, (cw - 56) * frac * prog), 22, 7); ctx.fillStyle = col; ctx.fill();
          fy += 82;
        }
      }
      ctx.restore();

      ctx.save();
      if (this.applyEmilEnter(ctx, c2x + cw * 0.5, cy + ch * 0.5, localT, 0.20, 0.26, 14, 0.95)) {
        this.drawCard(ctx, c2x, cy, cw, ch);
        ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
        ctx.font = this.font(700, 17); ctx.fillStyle = ST.ink;
        ctx.fillText("PEAK MEMORY FOOTPRINT", c2x + 28, cy + 40);
        this.rr(ctx, c2x + cw - 150, cy + 19, 122, 28, 7);
        ctx.fillStyle = rgba(ST.mint, 0.10); ctx.fill();
        ctx.strokeStyle = rgba(ST.mint, 0.30); ctx.lineWidth = 1.0; ctx.stroke();
        ctx.font = this.font(700, 12.5); ctx.fillStyle = ST.mint; ctx.textAlign = "center";
        ctx.fillText("~3× LESS RAM", c2x + cw - 89, cy + 37);

        const ramRows = [
          ["Three.js (Headless Chrome)", 1.0, "Heavy browser tree", ST.slate, ST.inkMid, p1],
          ["Jolteon (Native Metal GPU)", 435 / 1255, "~3× leaner", ST.mint, ST.mint, p2],
        ];
        let fy = cy + 98;
        for (const [lbl, frac, val, col, valCol, prog] of ramRows) {
          ctx.textAlign = "left"; ctx.font = this.font(600, 15.5); ctx.fillStyle = ST.inkMid; ctx.fillText(lbl, c2x + 28, fy);
          ctx.textAlign = "right"; ctx.font = this.font(700, 15.5); ctx.fillStyle = valCol; ctx.fillText(val, c2x + cw - 28, fy);
          this.rr(ctx, c2x + 28, fy + 14, cw - 56, 22, 7); ctx.fillStyle = ST.trackBg; ctx.fill();
          this.rr(ctx, c2x + 28, fy + 14, Math.max(20, (cw - 56) * frac * prog), 22, 7); ctx.fillStyle = col; ctx.fill();
          fy += 82;
        }
      }
      ctx.restore();

      const orbReacts = [0.95, 3.6, 6.8];
      this.drawConfetti(ctx, 118, 790, 0.95, localT, 20, 165);
      this.drawCycloSprite(ctx, 118, 830, 1.04, localT, dur, {
        shape: "orb", body: "#5f82f6", mood: "happy", enterAt: 0.10, reactAt: orbReacts, arcDir: 1,
      }, P);
      this.drawBubble(ctx, 118, 742, "So smooth!", ST.mint, 0.90, localT, "left", orbReacts, 1);

      this.drawCycloSprite(ctx, 1800, 832, 1.02, localT, dur, {
        shape: "pill", body: "#f08c68", mood: "curious", enterAt: 0.16, wobble: true, reactAt: [1.45], arcDir: -1,
      }, P);
      this.drawBubble(ctx, 1800, 744, "Chrome RAM?!", ST.gold, 1.40, localT, "right", [1.45], -1);
    }

    // ─────────────────────────────────────────────────────────────────────────
    // CUT 4: CLEAN LIGHT IN 7 KB (MetalRR Split-Wipe)
    // ─────────────────────────────────────────────────────────────────────────
    drawCut4(ctx, W, H, localT, dur, P) {
      this.drawHeader(ctx, W, "METALRR // 7 KB EMBEDDED DENOISER", "SMOOTH NOISE  ·  SHARP EDGES  ·  ZERO EXTERNAL WEIGHTS", ST.mint, localT);

      const cycle = 4.2;
      const tW = Math.max(0, localT - 0.55);
      const phase = (tW % cycle) / cycle;
      let wipeE;
      if (phase < 0.44) {
        wipeE = easeInOutEmil(phase / 0.44);
      } else if (phase < 0.50) {
        wipeE = 1.0;
      } else if (phase < 0.94) {
        wipeE = 1.0 - easeInOutEmil((phase - 0.50) / 0.44);
      } else {
        wipeE = 0.0;
      }
      const splitU = lerp(0.80, 0.20, wipeE);
      const knobPulse = 1.0 + 0.09 * Math.sin(phase * Math.PI * 4) * Math.sin(phase * Math.PI * 4);

      const drawSplitPanel = (x, y, w, h, rawKey, rrKey, title, leftBadge, rightBadge, statLeft, statRight, accent, delay) => {
        ctx.save();
        if (this.applyEmilEnter(ctx, x + w * 0.5, y + h * 0.5, localT, delay, 0.26, 14, 0.95)) {
          this.drawCard(ctx, x, y, w, h);
          ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
          ctx.font = this.font(700, 17); ctx.fillStyle = ST.ink;
          ctx.fillText(title, x + 26, y + 38);

          const ix = x + 22, iy = y + 58, iw = w - 44, ih = h - 124;
          this.drawImageCard(ctx, rrKey, ix, iy, iw, ih, 12, 0.35);
          const splitX = ix + iw * splitU;
          const rawIm = this.images[rawKey];
          if (rawIm) {
            ctx.save();
            this.rr(ctx, ix, iy, iw, ih, 12);
            ctx.clip();
            ctx.beginPath();
            ctx.rect(ix, iy, splitX - ix, ih);
            ctx.clip();
            const sw = rawIm.naturalWidth || rawIm.width;
            const sh = rawIm.naturalHeight || rawIm.height;
            const sc = Math.max(iw / sw, ih / sh);
            ctx.drawImage(rawIm, ix + (iw - sw * sc) * 0.5, iy + (ih - sh * sc) * 0.5, sw * sc, sh * sc);
            ctx.restore();
          }
          ctx.save();
          ctx.shadowColor = "rgba(0, 0, 0, 0.55)";
          ctx.shadowBlur = 12;
          ctx.strokeStyle = ST.ink;
          ctx.lineWidth = 2.5;
          ctx.beginPath(); ctx.moveTo(splitX, iy); ctx.lineTo(splitX, iy + ih); ctx.stroke();
          ctx.translate(splitX, iy + ih * 0.5);
          ctx.scale(knobPulse, knobPulse);
          ctx.fillStyle = accent;
          ctx.beginPath(); ctx.arc(0, 0, 17, 0, Math.PI * 2); ctx.fill();
          ctx.strokeStyle = "#090b0f"; ctx.lineWidth = 2.5; ctx.stroke();
          ctx.fillStyle = "#090b0f"; ctx.font = this.font(800, 14); ctx.textAlign = "center";
          ctx.fillText("↔", 0, 5);
          ctx.restore();

          [[ix + 14, iy + 14, leftBadge, ST.inkMid, "left"], [ix + iw - 14, iy + 14, rightBadge, accent, "right"]].forEach(([bx, by, txt, col, al]) => {
            ctx.font = this.font(700, 13);
            const bw = ctx.measureText(txt).width + 26;
            const rx = al === "left" ? bx : bx - bw;
            this.rr(ctx, rx, by, bw, 30, 8);
            ctx.fillStyle = "rgba(9, 11, 15, 0.86)"; ctx.fill();
            ctx.strokeStyle = rgba(col, 0.55); ctx.lineWidth = 1.25; ctx.stroke();
            ctx.fillStyle = col; ctx.textAlign = "center"; ctx.textBaseline = "middle";
            ctx.fillText(txt, rx + bw * 0.5, by + 15.5);
          });

          ctx.textBaseline = "alphabetic";
          ctx.textAlign = "left"; ctx.font = this.font(600, 14.5); ctx.fillStyle = ST.muted;
          ctx.fillText(statLeft, ix + 8, y + h - 24);
          ctx.textAlign = "right"; ctx.font = this.font(700, 15.5); ctx.fillStyle = accent;
          ctx.fillText(statRight, ix + iw - 8, y + h - 24);
        }
        ctx.restore();
      };

      drawSplitPanel(
        64, 118, 876, 694,
        "exeter_2spp_raw", "exeter_2spp_rr",
        "EXETER LIBRARY · 2 LIGHT RAYS PER PIXEL",
        "RAW 2 SPP", "METALRR (7 KB)",
        "Raw: heavy bounce-light grain", "MetalRR: smooth shading · crisp seams", ST.mint, 0.04
      );
      drawSplitPanel(
        980, 118, 876, 694,
        "pavilion_2spp_raw", "pavilion_2spp_rr",
        "OCULUS PAVILION · 2 LIGHT RAYS PER PIXEL",
        "RAW 2 SPP", "METALRR (7 KB)",
        "Raw: noisy architectural shadows", "MetalRR: clean light · sharp edges", ST.gold, 0.10
      );

      const dropR = [1.35, 5.2];
      const cloudR = [1.95, 5.8];
      this.drawConfetti(ctx, 760, 905, 1.35, localT, 22, 185);
      this.drawCycloSprite(ctx, 760, 946, 1.00, localT, dur, {
        shape: "drop", body: "#4cc9d8", mood: "happy", enterAt: 0.10, reactAt: dropR, arcDir: 1,
      }, P);
      this.drawBubble(ctx, 760, 862, "Only 7 KB!", ST.mint, 1.10, localT, "center", dropR, 1);

      this.drawCycloSprite(ctx, 1160, 946, 1.00, localT, dur, {
        shape: "cloud", body: "#9c75ec", mood: "happy", enterAt: 0.16, reactAt: cloudR, arcDir: -1,
      }, P);
      this.drawBubble(ctx, 1160, 862, "So crisp!", ST.gold, 1.75, localT, "center", cloudR, -1);
    }

    // ─────────────────────────────────────────────────────────────────────────
    // CUT 5: MATCHED 32-SAMPLE PATH TRACING vs BLENDER CYCLES CPU + CAST WAVE
    // ─────────────────────────────────────────────────────────────────────────
    drawCut5(ctx, W, H, localT, dur, P) {
      this.drawCenterHeader(ctx, W, "PATH TRACING // 32-SAMPLE METAL GPU vs BLENDER CYCLES CPU", ST.mint, localT);

      const uBeat = clamp(localT / Math.max(0.1, dur), 0, 1);
      ctx.save();
      if (this.applyEmilEnter(ctx, 170 + 380, 116 + 208, localT, 0.04, 0.26, 14, 0.95)) {
        this.drawOrbitCard(ctx, "optics_dolly", "optics_hero", uBeat, 170, 116, 760, 416, 16, 0.55);
        this.drawRenderPill(ctx, 192, 138, "REFRACTIVE OPTICS · LIVE METAL 3", ST.mint);
      }
      ctx.restore();

      ctx.save();
      if (this.applyEmilEnter(ctx, 990 + 380, 116 + 208, localT, 0.10, 0.26, 14, 0.95)) {
        this.drawOrbitCard(ctx, "louvers_dolly", "louvers_hero", 1.0 - uBeat * 0.85, 990, 116, 760, 416, 16, 0.55);
        this.drawRenderPill(ctx, 1012, 138, "TIMBER LOUVERS · LIVE METAL 3", ST.gold);
      }
      ctx.restore();

      const hx = 170, hy = 556, hw = 1580, hh = 248;
      ctx.save();
      if (this.applyEmilEnter(ctx, hx + hw * 0.5, hy + hh * 0.5, localT, 0.14, 0.26, 14, 0.95)) {
        this.drawCard(ctx, hx, hy, hw, hh);
        ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
        ctx.font = this.font(700, 15.5); ctx.fillStyle = ST.ink;
        ctx.fillText("MATCHED 32-SAMPLE PATH TRACING (SHORTER IS FASTER)", hx + 32, hy + 38);

        this.rr(ctx, hx + hw - 470, hy + 24, 14, 14, 4); ctx.fillStyle = ST.mint; ctx.fill();
        ctx.font = this.font(600, 13); ctx.fillStyle = ST.inkMid; ctx.fillText("JOLTEON METAL GPU", hx + hw - 448, hy + 36);
        this.rr(ctx, hx + hw - 266, hy + 24, 14, 14, 4); ctx.fillStyle = ST.slateDim; ctx.fill();
        ctx.fillText("BLENDER CYCLES CPU", hx + hw - 244, hy + 36);

        ctx.strokeStyle = ST.hairline;
        ctx.beginPath(); ctx.moveTo(hx + 32, hy + 56); ctx.lineTo(hx + hw - 32, hy + 56); ctx.stroke();

        const p1 = easeOutEmil(clamp((localT - 0.30) / 0.95, 0, 1));
        const p2 = easeOutEmil(clamp((localT - 0.42) / 0.95, 0, 1));
        const rows = [
          ["STUDIO (32 SPP)", 0.725, 5.116, "Under a second on Metal GPU  vs  Cycles CPU", ST.mint, p1],
          ["ARCHITECTURE (32 SPP)", 4.264, 13.617, "Over 3× faster on Metal GPU  vs  Cycles CPU", ST.gold, p2],
        ];

        let ry = hy + 88;
        const barX = hx + 270, barW = 700;
        for (const [lbl, jSec, bSec, note, col, prog] of rows) {
          ctx.textAlign = "left"; ctx.font = this.font(700, 16); ctx.fillStyle = ST.ink;
          ctx.fillText(lbl, hx + 32, ry + 18);

          // Recessed background track
          this.rr(ctx, barX, ry, barW, 24, 7);
          ctx.fillStyle = ST.trackBg; ctx.fill();
          // Blender Cycles CPU full bar (muted technical slate)
          this.rr(ctx, barX, ry, Math.max(16, barW * prog), 24, 7);
          ctx.fillStyle = ST.slateDim; ctx.fill();
          // Jolteon Metal GPU luminous overlay bar
          const jw = Math.max(22, barW * (jSec / bSec) * prog);
          this.rr(ctx, barX, ry, jw, 24, 7);
          ctx.fillStyle = col; ctx.fill();

          ctx.textAlign = "left"; ctx.font = this.font(700, 15.5); ctx.fillStyle = col;
          ctx.fillText(note, barX + barW + 26, ry + 18);
          ry += 84;
        }
      }
      ctx.restore();

      const cast = [
        ["drop", "#4cc9d8"], ["triangle", "#e8be56"], ["cloud", "#9c75ec"],
        ["orb", "#5f82f6"], ["pill", "#f08c68"], ["clover", "#5ad488"],
      ];
      cast.forEach(([sh, col], i) => {
        const cx = 290 + i * 268;
        this.drawCycloSprite(ctx, cx, 945, 0.94, localT, dur, {
          shape: sh, body: col, mood: "happy",
          enterAt: 0.08 + i * 0.045,
          reactAt: [0.65 + i * 0.16, 3.85 + i * 0.14],
          arcDir: i % 2 === 0 ? 1 : -1,
        }, P);
      });
      this.drawConfetti(ctx, W * 0.5, 850, 1.25, localT, 32, 280);
    }

    // ─────────────────────────────────────────────────────────────────────────
    // CUT 6: FINALE — 4-RENDER SHELF + FULL CAST + JOLTEON WORDMARK
    // ─────────────────────────────────────────────────────────────────────────
    drawCut6(ctx, W, H, localT, dur, P) {
      this.drawCenterHeader(ctx, W, "ZERO THIRD-PARTY RUST DEPS // CLI · MCP · WASM", ST.mint, localT);

      const uBeat = clamp(localT / Math.max(0.1, dur), 0, 1);
      const shelf = [
        ["exeter_dolly", "exeter_hero", "EXETER LIBRARY", "METAL 3 · PASS", ST.mint],
        ["pavilion_dolly", "pavilion_hero", "OCULUS PAVILION", "METAL 3 · PASS", ST.gold],
        ["louvers_dolly", "louvers_hero", "TIMBER LOUVERS", "METAL 3 · PASS", ST.cyan],
        ["optics_dolly", "optics_hero", "REFRACTIVE OPTICS", "METAL 3 · PASS", ST.lavender],
      ];
      const sw = 410, sh = 310, gap = 36;
      const sx0 = (W - (sw * 4 + gap * 3)) * 0.5;
      shelf.forEach(([seqKey, fallbackKey, title, stat, col], i) => {
        const dt = localT - (0.06 + i * 0.065);
        if (dt <= 0) return;
        const sp = spring(dt, 310, 21, 1.0);
        const a = easeOutEmil(clamp(dt / 0.18, 0, 1));
        const sc = lerp(0.92, 1.0, sp);
        const x = sx0 + i * (sw + gap);
        const y = 136 + lerp(22, 0, easeOutEmil(clamp(dt / 0.28, 0, 1)));
        ctx.save();
        ctx.globalAlpha *= a;
        ctx.translate(x + sw * 0.5, y + sh * 0.5);
        ctx.scale(sc, sc);
        ctx.translate(-(x + sw * 0.5), -(y + sh * 0.5));
        this.drawCard(ctx, x, y, sw, sh);
        this.drawOrbitCard(ctx, seqKey, fallbackKey, uBeat, x + 12, y + 12, sw - 24, sh - 62, 10, 0.25);
        ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
        ctx.font = this.font(700, 14); ctx.fillStyle = ST.ink;
        ctx.fillText(title, x + 20, y + sh - 20);
        ctx.textAlign = "right"; ctx.font = this.font(700, 13.5); ctx.fillStyle = col;
        ctx.fillText(stat, x + sw - 20, y + sh - 20);
        ctx.restore();
      });

      const cast = [
        ["drop", "#4cc9d8"], ["triangle", "#e8be56"], ["cloud", "#9c75ec"],
        ["orb", "#5f82f6"], ["pill", "#f08c68"], ["clover", "#5ad488"],
      ];
      cast.forEach(([sh, col], i) => {
        const cx = 310 + i * 260;
        this.drawCycloSprite(ctx, cx, 598, 1.04, localT, dur, {
          shape: sh, body: col, mood: "happy",
          enterAt: 0.14 + i * 0.045,
          reactAt: [0.55 + i * 0.11, 3.0 + i * 0.11],
          arcDir: i % 2 === 0 ? 1 : -1,
        }, P);
      });
      this.drawConfetti(ctx, 480, 540, 0.55, localT, 26, 220);
      this.drawConfetti(ctx, 1440, 540, 0.68, localT, 26, 220);

      // Crisp white OpenMono JOLTEON wordmark + pulsing emerald/gold cursor!
      const titleDt = localT - 0.28;
      if (titleDt > 0) {
        const te = easeOutEmil(clamp(titleDt / 0.28, 0, 1));
        const sc = lerp(0.94, 1.0, te);
        ctx.save();
        ctx.globalAlpha *= easeOutEmil(clamp(titleDt / 0.20, 0, 1));
        ctx.translate(W * 0.5, 808 + lerp(14, 0, te));
        ctx.scale(sc, sc);
        ctx.translate(-W * 0.5, -808);
        ctx.font = this.font(800, 114);
        ctx.fillStyle = ST.ink;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("JOLTEON", W * 0.5 - 12, 808);
        const ww = ctx.measureText("JOLTEON").width;
        const blink = 0.35 + 0.65 * (0.5 + 0.5 * Math.cos(localT * 6.5));
        ctx.globalAlpha *= blink;
        this.rr(ctx, W * 0.5 + ww * 0.5 + 8, 754, 18, 102, 4);
        ctx.fillStyle = ST.mint;
        ctx.fill();
        ctx.restore();
      }

      // Sleek BoneDry-style bottom footer bar (1px top hairline + crisp mono CTA!)
      const ftDt = localT - 0.32;
      if (ftDt > 0) {
        const fe = easeOutEmil(clamp(ftDt / 0.26, 0, 1));
        ctx.save();
        ctx.globalAlpha *= fe;
        ctx.strokeStyle = ST.hairline;
        ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.moveTo(64, 926); ctx.lineTo(W - 64, 926); ctx.stroke();

        ctx.font = this.font(600, 16); ctx.textBaseline = "middle";
        ctx.textAlign = "left"; ctx.fillStyle = ST.muted;
        ctx.fillText("PURE RUST  ·  ZERO EXTERNAL CRATES  ·  CLI · MCP · WASM", 64, 968);

        ctx.textAlign = "right"; ctx.fillStyle = ST.mint;
        ctx.fillText("github.com/wrong-nebula/jolteon", W - 64, 968);
        ctx.restore();
      }
    }

    renderFrame(ctx, W, H, t) {
      // Matte Carbon-Obsidian void + ultra-subtle studio radial ambient glow
      ctx.fillStyle = ST.bg;
      ctx.fillRect(0, 0, W, H);
      const glow = ctx.createRadialGradient(W * 0.28, H * 0.14, 40, W * 0.28, H * 0.14, W * 0.72);
      glow.addColorStop(0, "rgba(110, 231, 156, 0.036)");
      glow.addColorStop(0.55, "rgba(25, 34, 52, 0.024)");
      glow.addColorStop(1, "rgba(9, 11, 15, 0)");
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, W, H);

      let seg = this.schedule[this.schedule.length - 1];
      for (const s of this.schedule) {
        if (t >= s.start_sec && t < s.end_sec) { seg = s; break; }
      }
      const localT = Math.max(0, t - seg.start_sec);
      const dur = seg.dur_sec;
      const P = this.prism.getPalette();

      if (seg.id === "j60_b01") this.drawCut1(ctx, W, H, localT, dur, P);
      else if (seg.id === "j60_b02") this.drawCut2(ctx, W, H, localT, dur, P);
      else if (seg.id === "j60_b03") this.drawCut3(ctx, W, H, localT, dur, P);
      else if (seg.id === "j60_b04") this.drawCut4(ctx, W, H, localT, dur, P);
      else if (seg.id === "j60_b05") this.drawCut5(ctx, W, H, localT, dur, P);
      else this.drawCut6(ctx, W, H, localT, dur, P);

      const totalDur = this.schedule[this.schedule.length - 1].end_sec;
      this.drawProgressStrip(ctx, W, H, t, totalDur);

      // Silky Emil-eased obsidian cut fade
      const isLast = seg.id === this.schedule[this.schedule.length - 1].id;
      let fade = 1.0;
      if (localT < 0.14) fade = easeOutEmil(localT / 0.14);
      if (!isLast && localT > dur - 0.10) fade = Math.min(fade, easeOutEmil((dur - localT) / 0.10));
      if (isLast && localT > dur - 0.36) fade = Math.min(fade, easeOutEmil((dur - localT) / 0.36));
      const df = 1.0 - fade;
      if (df > 0.002) {
        ctx.fillStyle = `rgba(9, 11, 15, ${clamp(df, 0, 1).toFixed(3)})`;
        ctx.fillRect(0, 0, W, H);
      }
    }
  }

  global.JolteonCyclo60sEngine = JolteonCyclo60sEngine;
})(window);
