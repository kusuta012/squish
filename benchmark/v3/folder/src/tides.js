export function levels(csv) {
  const rows = csv.trimEnd().split('\n').slice(1)
  return rows.map(row => row.split(',')[2]).filter(value => value !== '').map(Number)
}

export function range(csv) {
  const heights = levels(csv)
  if (heights.length === 0) return null
  return { low: Math.min(...heights), high: Math.max(...heights) }
}
