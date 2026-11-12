export interface CircuitPitLoss {
  seconds: number;
  circuit: string;
  laps: number;
  source: string;
  sourceUrl: string;
  basis: string;
}

function formulaOnePreview(circuit: string, laps: number, seconds: number, article: string, year = 2026): CircuitPitLoss {
  return {
    circuit, laps, seconds,
    source: 'Formula 1',
    sourceUrl: `https://www.formula1.com/en/latest/article/need-to-know-the-most-important-facts-stats-and-trivia-ahead-of-${article}`,
    basis: `${year} race preview estimate`,
  };
}

// Circuit defaults and scheduled full Grand Prix distances follow the circuit
// pages linked from https://www.formula1.com/en/racing/2026. Time loss is the
// race-time cost of a normal green-flag tyre change, using the published estimate.
const circuits = {
  albertPark: formulaOnePreview('Albert Park', 58, 19.30,
    'the-2026.7gyyqNLcwuCPZdXvgGwhCM'),
  shanghai: formulaOnePreview('Shanghai International Circuit', 56, 23.67,
    'the-2026-chinese-grand-prix.2KbEu5okNlIMtVgklEpGJT'),
  suzuka: formulaOnePreview('Suzuka Circuit', 53, 23.75,
    'the-2026-japanese-grand-prix.59xoCL07qjNCWPVzBJOmK2'),
  miami: formulaOnePreview('Miami International Autodrome', 57, 18.76,
    'the-2026-miami-grand-prix.6CaXXUBmgXIxzTWv26Qc6b'),
  montreal: formulaOnePreview('Circuit Gilles Villeneuve', 70, 18.25,
    '2026-canadian-grand-prix.5mxhs5HB0dFrvjaz7sbBGR'),
  monaco: formulaOnePreview('Circuit de Monaco', 78, 19.92,
    'the-2026-monaco-grand-prix.1dphiN7qz6fiI4sm4MaC4V'),
  barcelona: formulaOnePreview('Circuit de Barcelona-Catalunya', 66, 22.96,
    'the-2026-barcelona-catalunya-grand-prix.51RmTAVS0jveoGWnBr9Ul'),
  spielberg: formulaOnePreview('Red Bull Ring', 71, 20.02,
    'the-2026-austrian-grand-prix.5c3It3dAheBaaNuzedrXPx'),
  silverstone: formulaOnePreview('Silverstone Circuit', 52, 20,
    'the-2026-british-grand-prix.6zB1eKpKSqJjdYtLxye7eG'),
  spa: formulaOnePreview('Circuit de Spa-Francorchamps', 44, 18.5,
    'the-2026-belgian-grand-prix.79EYKMXkm1MLXnciMgrPyY'),
  hungaroring: formulaOnePreview('Hungaroring', 70, 20.56,
    'the-2026-hungarian-grand-prix.5Zhle8vMBDwzt2OSoCgk4d'),
  zandvoort: formulaOnePreview('Circuit Zandvoort', 72, 18.09,
    'the-2026-dutch-grand-prix.7rXg1scAXG5IMsHc9k74g4'),
  monza: formulaOnePreview('Autodromo Nazionale Monza', 53, 24.14,
    'the-2026-italian-grand-prix.3R2slU8oSHdeOc5lidJDGy'),
  madring: {
    circuit: 'Madring', laps: 57, seconds: 25,
    source: 'Pirelli',
    sourceUrl: 'https://www.formula1.com/en/latest/article/what-tyres-will-the-teams-and-drivers-have-for-the-2026-spanish-grand-prix.2vlcVOBnZUFRCooVcqWG7n',
    basis: '2026 circuit preview graphic estimate',
  },
  baku: formulaOnePreview('Baku City Circuit', 51, 19.27,
    'the-2026-azerbaijan-grand-prix.3PkKCxoeboOkSc18pCB2z'),
  sepang: formulaOnePreview('Sepang International Circuit', 56, 23.7,
    'the-2026-bahrain-grand-prix-in-malaysia.7q5fTKLLQ5TrEcsNerl406'),
  marinaBay: formulaOnePreview('Marina Bay Street Circuit', 62, 22.44,
    'the-2026-singapore-grand-prix.2yF5JZuQTWUoUmbDH4niHv'),
  austin: formulaOnePreview('Circuit of The Americas', 56, 19.90,
    'the-2026-united-states-grand-prix.3yCUtnzlXLwOvhVtmsdVRK'),
  mexicoCity: formulaOnePreview('Autódromo Hermanos Rodríguez', 71, 21.78,
    'the-2026-mexico-city-grand-prix.7n5BnpkqmEkgJR61h8yqGv'),
  interlagos: formulaOnePreview('Autódromo José Carlos Pace', 71, 21.83,
    'the-2026-sao-paulo-grand-prix.3w1LZutz0yrGfP2Iz38vd8'),
  lasVegas: formulaOnePreview('Las Vegas Strip Circuit', 50, 20,
    'the-2025-las.2I0688JAOAFKCPbDIZGPZo', 2025),
  lusail: formulaOnePreview('Lusail International Circuit', 57, 26.3,
    'the-2025-qatar-grand-prix.6DxCdCUowmWJJQMOTOPZI7', 2025),
  yasMarina: formulaOnePreview('Yas Marina Circuit', 58, 21,
    'the-2025-abu.5pGXiI5uO3um15txovxKwc', 2025),
  sakhir: formulaOnePreview('Bahrain International Circuit', 57, 22.9,
    'the-2025-bahrain-grand-prix.2UBRH78pLhBrYbZoChAvHZ', 2025),
  jeddah: formulaOnePreview('Jeddah Corniche Circuit', 50, 19.2,
    'the-2025-saudi-arabian-grand-prix.6A0OrkHOtZDMRyFg16hMbY', 2025),
  imola: formulaOnePreview('Autodromo Enzo e Dino Ferrari', 63, 28.2,
    'the-2025-emilia-romagna-grand-prix.7tIS2Cfdc8PVE1gUCVqJHI', 2025),
} satisfies Record<string, CircuitPitLoss>;

const eventAliases = new Map<string, keyof typeof circuits>([
  ['australian', 'albertPark'], ['australia', 'albertPark'], ['albert park', 'albertPark'],
  ['chinese', 'shanghai'], ['china', 'shanghai'], ['shanghai', 'shanghai'],
  ['japanese', 'suzuka'], ['japan', 'suzuka'], ['suzuka', 'suzuka'],
  ['miami', 'miami'],
  ['canadian', 'montreal'], ['canada', 'montreal'], ['montreal', 'montreal'],
  ['monaco', 'monaco'], ['monte carlo', 'monaco'],
  ['barcelona', 'barcelona'], ['barcelona catalunya', 'barcelona'],
  ['austrian', 'spielberg'], ['austria', 'spielberg'], ['styrian', 'spielberg'], ['red bull ring', 'spielberg'],
  ['british', 'silverstone'], ['great britain', 'silverstone'], ['silverstone', 'silverstone'],
  ['belgian', 'spa'], ['belgium', 'spa'], ['spa francorchamps', 'spa'],
  ['hungarian', 'hungaroring'], ['hungary', 'hungaroring'], ['hungaroring', 'hungaroring'],
  ['dutch', 'zandvoort'], ['netherlands', 'zandvoort'], ['zandvoort', 'zandvoort'],
  ['italian', 'monza'], ['italy', 'monza'], ['monza', 'monza'],
  ['madring', 'madring'], ['madrid', 'madring'],
  ['azerbaijan', 'baku'], ['baku', 'baku'],
  ['bahrain in malaysia', 'sepang'], ['bahrain malaysia', 'sepang'],
  ['malaysian', 'sepang'], ['malaysia', 'sepang'], ['sepang', 'sepang'],
  ['singapore', 'marinaBay'], ['marina bay', 'marinaBay'],
  ['united states', 'austin'], ['us', 'austin'], ['usa', 'austin'], ['austin', 'austin'],
  ['mexico city', 'mexicoCity'], ['mexican', 'mexicoCity'], ['mexico', 'mexicoCity'],
  ['sao paulo', 'interlagos'], ['brazilian', 'interlagos'], ['brazil', 'interlagos'], ['interlagos', 'interlagos'],
  ['las vegas', 'lasVegas'],
  ['qatar', 'lusail'], ['lusail', 'lusail'], ['losail', 'lusail'],
  ['abu dhabi', 'yasMarina'], ['yas marina', 'yasMarina'],
  ['sakhir', 'sakhir'],
  ['saudi arabian', 'jeddah'], ['saudi arabia', 'jeddah'], ['jeddah', 'jeddah'],
  ['emilia romagna', 'imola'], ['imola', 'imola'],
]);

export function getCircuitPitLoss(year: number, round: number, event: string): CircuitPitLoss | undefined {
  const name = event.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase()
    .replace(/\b(?:grand prix|gp)\b/g, ' ').replace(/[^a-z0-9]+/g, ' ').trim();

  if (name === 'bahrain') return year === 2026 ? circuits.sepang : circuits.sakhir;
  if (name === 'spain' && year === 2026 && round === 7) return circuits.barcelona;
  if (name === 'spanish' || name === 'spain') return year >= 2026 ? circuits.madring : circuits.barcelona;

  const circuit = eventAliases.get(name);
  return circuit ? circuits[circuit] : undefined;
}
