export default function ZoneLegend({ buy = 'Buy zone', sell = 'Sell zone' }) {
  return (
    <ul className="legend">
      <li><span className="swatch swatch-buy" />{buy}</li>
      <li><span className="swatch swatch-sell" />{sell}</li>
    </ul>
  );
}
