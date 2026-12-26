/** A row of figures.  `items`: { label, value, tone } */
export default function Stats({ items }) {
  return (
    <dl className="stats">
      {items.map(({ label, value, tone }) => (
        <div key={label}><dt>{label}</dt><dd className={tone}>{value}</dd></div>
      ))}
    </dl>
  );
}
