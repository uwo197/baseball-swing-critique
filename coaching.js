
// coaching.js — rule-based coaching tips

export function generateCoaching(m) {
  const tips = [];

  // Head stability
  if (m.headStabilityScore >= 0.80) tips.push("Great head stillness—eyes stay level into contact.");
  else tips.push("Reduce head drift—lock eyes on the contact point; keep chin level through swing.");

  // Hip–shoulder separation
  if (m.separationDeg >= 25 && m.separationDeg <= 45)
    tips.push("Good hip–shoulder separation—efficient coil before launch.");
  else if (m.separationDeg < 25)
    tips.push("Increase coil—load hips slightly ahead of shoulders to create torque.");
  else
    tips.push("Avoid early over-rotation—stay stacked until heel plant, then fire.");

  // Stride
  const stridePct = m.stridePct * 100;
  if (stridePct >= 10 && stridePct <= 18)
    tips.push("Controlled stride length—balanced and repeatable.");
  else if (stridePct < 10)
    tips.push("Consider lengthening stride slightly to build momentum while staying centered.");
  else
    tips.push("Shorten stride slightly to prevent drifting—land firm on a strong front side.");

  // Weight transfer
  if (m.weightShift > 0.15) tips.push("Strong weight transfer—hips drive toward pitcher at contact.");
  else tips.push("Finish through the ball—drive hips forward and post on a firm front side.");

  // Rotation timing
  if (m.rotationPeakLeadMs >= 50 && m.rotationPeakLeadMs <= 120)
    tips.push("Explosive turn peaking just before contact—good barrel speed.");
  else
    tips.push("Start the hip/shoulder turn slightly earlier to maximize speed at contact.");

  return { tips };
}
