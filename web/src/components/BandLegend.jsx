import { PATTERNS } from '../lib/chart';

export default function BandLegend({ bands, markers }) {
  return (
    <ul className="legend">
      {bands && <li><span className="swatch swatch-band" />Expected high to low</li>}
      {markers && <li><span aria-hidden="true">▲</span>{PATTERNS.above}</li>}
      {markers && <li><span aria-hidden="true">▼</span>{PATTERNS.below}</li>}
    </ul>
  );
}
