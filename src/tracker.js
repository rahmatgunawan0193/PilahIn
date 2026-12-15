// Tracker IoU greedy: ID konsisten, kotak dihaluskan (EMA), kelas distabilkan
// dengan voting skor, dan objek baru baru dianggap "terkonfirmasi" setelah
// terlihat beberapa frame berturut-turut (mengurangi kedipan dan temuan palsu).

function iou(a, b) {
  const iw = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const ih = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = iw * ih;
  const aa = (a[2] - a[0]) * (a[3] - a[1]);
  const ab = (b[2] - b[0]) * (b[3] - b[1]);
  return inter / (aa + ab - inter + 1e-9);
}

let nextId = 1;

class Track {
  constructor(d) {
    this.id = nextId++;
    this.box = [d.x1, d.y1, d.x2, d.y2];
    this.conf = d.score;
    this.clsScore = new Map([[d.cls, d.score]]);
    this.hits = 1;
    this.missed = 0;
    this.logged = false; // sudah dicatat sebagai temuan?
  }

  get cls() {
    let best = -1;
    let bs = -1;
    for (const [k, v] of this.clsScore) {
      if (v > bs) {
        bs = v;
        best = k;
      }
    }
    return best;
  }

  update(d, ema) {
    const nb = [d.x1, d.y1, d.x2, d.y2];
    for (let i = 0; i < 4; i++) this.box[i] = ema * this.box[i] + (1 - ema) * nb[i];
    this.conf = 0.5 * this.conf + 0.5 * d.score;
    this.clsScore.set(d.cls, (this.clsScore.get(d.cls) || 0) + d.score);
    this.hits += 1;
    this.missed = 0;
  }
}

export class Tracker {
  constructor({ iouThr = 0.25, maxMissed = 8, minHits = 3, hold = 2, ema = 0.6 } = {}) {
    this.iouThr = iouThr;
    this.maxMissed = maxMissed;
    this.minHits = minHits;
    this.hold = hold;
    this.ema = ema;
    this.tracks = [];
  }

  reset() {
    this.tracks = [];
  }

  /** dets: [{x1,y1,x2,y2,score,cls}] -> track yang layak ditampilkan. */
  update(dets) {
    const unmatched = new Set(dets.map((_, i) => i));
    const usedT = new Set();
    if (this.tracks.length && dets.length) {
      const pairs = [];
      for (let i = 0; i < this.tracks.length; i++) {
        const t = this.tracks[i];
        for (let j = 0; j < dets.length; j++) {
          const d = dets[j];
          let s = iou(t.box, [d.x1, d.y1, d.x2, d.y2]);
          if (d.cls !== t.cls && s < 0.6) s = 0;
          pairs.push([s, i, j]);
        }
      }
      pairs.sort((a, b) => b[0] - a[0]);
      for (const [s, i, j] of pairs) {
        if (s < this.iouThr) break;
        if (usedT.has(i) || !unmatched.has(j)) continue;
        this.tracks[i].update(dets[j], this.ema);
        usedT.add(i);
        unmatched.delete(j);
      }
    }
    this.tracks.forEach((t, i) => {
      if (!usedT.has(i)) t.missed += 1;
    });
    for (const j of unmatched) this.tracks.push(new Track(dets[j]));
    this.tracks = this.tracks.filter((t) => t.missed <= this.maxMissed);
    return this.tracks.filter((t) => t.hits >= this.minHits && t.missed <= this.hold);
  }
}
