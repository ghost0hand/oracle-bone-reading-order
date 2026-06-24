import { CHAIN_COLORS } from './constants';

export function getChainColor(chainId: number): string {
  return CHAIN_COLORS[chainId % CHAIN_COLORS.length];
}
