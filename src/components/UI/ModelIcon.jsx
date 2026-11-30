import { Table, Graph, TreeStructure, Plus, Cpu } from '@phosphor-icons/react';
import './ModelIcon.css';

/**
 * Icon for each prediction model (Phosphor Icons, duotone style).
 * None of these architectures has an official logo, so each icon reflects how the model works:
 *  - TabNet:          Table          → attention over tabular feature columns
 *  - DNN:             Graph          → layers of connected neurons
 *  - NODE:            TreeStructure  → ensemble of differentiable decision trees
 *  - NODE Augmented:  TreeStructure + "+" badge → decision trees with augmented features
 *
 * Colour follows `currentColor`, so it adapts to the surrounding text colour.
 */
const ICONS = {
  tabnet: Table,
  dnn: Graph,
  node: TreeStructure,
  node_augmented: TreeStructure,
};

// eslint-disable-next-line no-unused-vars -- strokeWidth is accepted for backwards compatibility and ignored
export default function ModelIcon({ model, size = 18, strokeWidth, weight = 'duotone', style, className = '', ...rest }) {
  const Icon = ICONS[model] || Cpu;
  const withBadge = model === 'node_augmented';

  return (
    <span
      className={`model-icon ${className}`}
      style={{ width: size, height: size, ...style }}
      aria-hidden="true"
      {...rest}
    >
      <Icon size={size} weight={weight} />
      {withBadge && (
        <span className="model-icon-badge" style={{ width: Math.max(9, size * 0.5), height: Math.max(9, size * 0.5) }}>
          <Plus size={Math.max(7, size * 0.36)} weight="bold" />
        </span>
      )}
    </span>
  );
}
