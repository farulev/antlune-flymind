// Builds the MuJoCo world for one fly: the flybody fly (mesh-free physics), a walled arena with
// food and water dishes, and kinematic (mocap) proxies standing in for the other flies and stages.
// Units follow flybody: cm, g, s. The floor is z = 0; a standing fly's thorax sits at z ~ 0.13.
export const DEFAULT_ENV = {
  arena: { radius: 4.0, wallHeight: 1.4, segments: 32, wallFriction: 1 },
  food: [
    { x: 1.25, y: 0.75, r: 0.42, sugar: 1.0, bitter: 0, water: 0.2, amount: 10, kind: 'food' },
    { x: -1.15, y: -0.75, r: 0.38, sugar: 0.05, bitter: 0, water: 1.0, amount: 10, kind: 'water' },
  ],
  bitterPatches: [],
  odors: [{ x: 1.25, y: 0.75, odor: 'vinegar', strength: 1.0, sigma: 1.4 }],
  obstacles: [],
  hazards: [],
  light: { sky: 1.0, sun: [0.3, 0.2, 1.0] },
  wind: [0, 0],
  threat: null,
};

export const PRESETS = {
  antlune: { label: 'Antlune FlyMind Lab (glass arena, food + water)', env: () => structuredClone(DEFAULT_ENV), flies: 5 },
  foraging: { label: 'Foraging arena (1 fly)', env: () => structuredClone(DEFAULT_ENV), flies: 1 },
  social: { label: 'Social colony (5 flies)', env: () => structuredClone(DEFAULT_ENV), flies: 5 },
  courtship: { label: 'Courtship: male and female', env: () => structuredClone(DEFAULT_ENV),
    flySpots: [{ pos: [-0.8, 0], yaw: 0, sex: 'm' }, { pos: [0.7, 0.3], yaw: 2.4, sex: 'f' }] },
};

export function buildWorldXML(flyXML, env, { flyPos = [0, 0, 0.13], flyYaw = 0, nProxies = 0 } = {}) {
  const a = env.arena, parts = [];
  parts.push('<geom name="floor" type="plane" size="' + (a.radius + 1) + ' ' + (a.radius + 1) + ' .1" rgba=".55 .5 .42 1" friction="1" solref="0.0005 1" group="0"/>');
  // Solid circular glass wall from box segments so no fly can pass through the glass
  const n = a.segments, t = 0.08;
  for (let k = 0; k < n; k++) {
    const th = (k + 0.5) / n * 2 * Math.PI, len = 2 * Math.PI * a.radius / n * 0.58;
    const x = (a.radius + t) * Math.cos(th), y = (a.radius + t) * Math.sin(th);
    parts.push('<geom name="wall' + k + '" type="box" size="' + t + ' ' + len.toFixed(4) + ' ' + (a.wallHeight / 2) + '" pos="' + x.toFixed(4) + ' ' + y.toFixed(4) + ' ' + (a.wallHeight / 2) + '" euler="0 0 ' + th.toFixed(4) + '" rgba=".35 .35 .38 1" group="0" contype="2" conaffinity="2" friction="' + (a.wallFriction ?? 0.1) + '"/>');
  }
  // Transparent glass lid so flying flies cannot escape above the enclosure
  parts.push('<geom name="ceiling" type="box" size="' + (a.radius + 0.5) + ' ' + (a.radius + 0.5) + ' 0.05" pos="0 0 ' + (a.wallHeight + 0.05).toFixed(4) + '" rgba=".8 .9 1 0.05" group="0" contype="2" conaffinity="2" friction="0.1"/>');

  (env.obstacles || []).forEach((o, k) => {
    if (o.type === 'box') parts.push('<geom name="obst' + k + '" type="box" size="' + o.sx + ' ' + o.sy + ' ' + (o.sz / 2) + '" pos="' + o.x + ' ' + o.y + ' ' + (o.sz / 2) + '" rgba=".25 .3 .25 1" group="0" contype="2" conaffinity="2" friction="' + (a.wallFriction ?? 0.1) + '"/>');
    else parts.push('<geom name="obst' + k + '" type="cylinder" size="' + o.r + ' ' + (o.sz / 2) + '" pos="' + o.x + ' ' + o.y + ' ' + (o.sz / 2) + '" rgba=".25 .3 .25 1" group="0" contype="2" conaffinity="2" friction="' + (a.wallFriction ?? 0.1) + '"/>');
  });
  // Food and water dishes are flat visual discs (no wall collision), seen by the eyes
  (env.food || []).forEach((f, k) => {
    const rgba = f.kind === 'water' ? '.45 .78 .92 1' : '.92 .76 .32 1';
    parts.push('<geom name="food' + k + '" type="cylinder" size="' + f.r + ' 0.002" pos="' + f.x + ' ' + f.y + ' 0.002" rgba="' + rgba + '" contype="0" conaffinity="0" group="0"/>');
  });
  (env.bitterPatches || []).forEach((f, k) => parts.push('<geom name="bitter' + k + '" type="cylinder" size="' + f.r + ' 0.002" pos="' + f.x + ' ' + f.y + ' 0.002" rgba=".3 .55 .85 1" contype="0" conaffinity="0" group="0"/>'));
  (env.hazards || []).forEach((h, k) => parts.push('<geom name="hazard' + k + '" type="cylinder" size="' + h.r + ' 0.002" pos="' + h.x + ' ' + h.y + ' 0.002" rgba=".85 .3 .2 1" contype="0" conaffinity="0" group="0"/>'));
  // Other flies and pre-adult organisms: kinematic ellipsoid proxies, collide with this fly and are visible
  for (let k = 0; k < nProxies; k++) {
    parts.push('<body name="proxy' + k + '" mocap="true" pos="' + (50 + k) + ' 50 -5"><geom name="proxy' + k + '_body" type="ellipsoid" size="0.22 0.13 0.10" pos="-0.02 0 0.02" rgba=".2 .15 .1 1" group="0" contype="2" conaffinity="2"/><geom name="proxy' + k + '_head" type="sphere" size="0.085" pos="0.11 0 0.02" rgba=".5 .1 .08 1" group="0" contype="2" conaffinity="2"/></body>');
  }
  parts.push('<body name="threat" mocap="true" pos="0 0 -20"><geom name="threat_geom" type="sphere" size="0.35" rgba=".05 .05 .06 1" contype="0" conaffinity="0" group="0"/></body>');
  const q = [Math.cos(flyYaw / 2), 0, 0, Math.sin(flyYaw / 2)];
  let xml = flyXML.replace('<worldbody>', '<worldbody>\n' + parts.join('\n'));
  xml = xml.replace('<body name="thorax" childclass="body">', '<body name="thorax" childclass="body" pos="' + flyPos.join(' ') + '" quat="' + q.map(v => v.toFixed(6)).join(' ') + '">');
  xml = xml.replace(/<size [^>]*\/>/, '<size njmax="600" nconmax="200" nkey="1"/>');
  xml = xml.replace('<geom type="capsule" contype="1" conaffinity="1" condim="1" group="4"', '<geom type="capsule" contype="3" conaffinity="3" condim="1" group="4"');
  xml = xml.replace('<geom friction="0.6" margin="0.0005" gap="0.0005" material="pink"/>', '<geom friction="0.6" margin="0.0005" gap="0.0005" material="pink" contype="1" conaffinity="1"/>');
  xml = xml.replace(/<geom name="((coxa|femur|tibia|tarsus)[^"]*_collision)"/g, '<geom name="$1" contype="1" conaffinity="1"');
  xml = xml.replace('timestep="0.0001"', 'timestep="0.0005"').replace('noslip_iterations="3"', 'noslip_iterations="0"').replace('cone="elliptic"', 'cone="pyramidal" iterations="25"');
  return xml;
}
