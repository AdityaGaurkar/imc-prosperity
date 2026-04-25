from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from datamodel import Order, OrderDepth, TradingState
except ImportError:
    @dataclass
    class Order:
        symbol: str
        price: int
        quantity: int

    @dataclass
    class OrderDepth:
        buy_orders: Dict[int, int]
        sell_orders: Dict[int, int]

    @dataclass
    class TradingState:
        timestamp: int
        traderData: str
        order_depths: Dict[str, OrderDepth]
        position: Dict[str, int]
        listings: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OptionQuote:
    symbol: str
    strike: float
    market_price: float
    time_to_expiry: float
    option_type: str = "call"


@dataclass
class TradeDecision:
    symbol: str
    side: str
    quantity: int
    market_price: float
    fair_price: float
    edge: float
    threshold: float


@dataclass
class StrategyConfig:
    ewma_alpha: float = 0.20
    initial_volatility: float = 0.20
    min_volatility: float = 0.01
    max_volatility: float = 3.0
    mc_simulations: int = 300
    mc_seed: int = 7
    edge_threshold_scale: float = 0.35
    min_threshold: float = 1.0
    position_sizing_k: float = 0.9
    max_option_position: int = 200
    max_total_option_exposure: int = 500
    inventory_soft_limit: int = 120
    hedge_delta: bool = True
    default_time_to_expiry: float = 5.0 / 252.0
    option_name_hints: Tuple[str, ...] = ("VOUCHER", "COUPON", "OPTION")
    underlying_product: Optional[str] = None
    voucher_strikes: Dict[str, float] = field(default_factory=dict)
    voucher_expiries: Dict[str, float] = field(default_factory=dict)
    voucher_types: Dict[str, str] = field(default_factory=dict)
    position_limits: Dict[str, int] = field(default_factory=dict)


@dataclass
class PortfolioState:
    option_positions: Dict[str, int] = field(default_factory=dict)
    underlying_position: int = 0

    def option_position(self, symbol: str) -> int:
        return self.option_positions.get(symbol, 0)

    def total_option_exposure(self) -> int:
        return sum(abs(position) for position in self.option_positions.values())


class EWMAVolatilityEstimator:
    def __init__(self, alpha: float, initial_volatility: float, min_volatility: float, max_volatility: float) -> None:
        self.alpha = alpha
        self.min_variance = min_volatility ** 2
        self.max_variance = max_volatility ** 2
        self._variance = min(max(initial_volatility ** 2, self.min_variance), self.max_variance)
        self.price_history: List[float] = []

    def update(self, price: float) -> float:
        if price <= 0:
            raise ValueError("Underlying price must be positive")

        if self.price_history:
            previous_price = self.price_history[-1]
            log_return = math.log(price / previous_price)
            realized_variance = log_return * log_return
            self._variance = self.alpha * realized_variance + (1.0 - self.alpha) * self._variance
            self._variance = min(max(self._variance, self.min_variance), self.max_variance)

        self.price_history.append(price)
        return math.sqrt(self._variance)

    @property
    def volatility(self) -> float:
        return math.sqrt(self._variance)


class MonteCarloOptionPricer:
    def __init__(self, simulations: int, seed: int) -> None:
        self.simulations = simulations
        self.random = random.Random(seed)

    def price(self, spot: float, strike: float, volatility: float, time_to_expiry: float, option_type: str) -> float:
        if spot <= 0 or strike <= 0:
            raise ValueError("Spot and strike must be positive")
        if time_to_expiry <= 0:
            return self._payoff(spot, strike, option_type)

        sigma_sqrt_t = volatility * math.sqrt(time_to_expiry)
        payoff_sum = 0.0
        half_sims = max(1, self.simulations // 2)

        for _ in range(half_sims):
            z = self.random.gauss(0.0, 1.0)
            payoff_sum += self._payoff(spot * math.exp(sigma_sqrt_t * z), strike, option_type)
            payoff_sum += self._payoff(spot * math.exp(-sigma_sqrt_t * z), strike, option_type)

        return payoff_sum / (2 * half_sims)

    @staticmethod
    def _payoff(terminal_spot: float, strike: float, option_type: str) -> float:
        if option_type == "put":
            return max(strike - terminal_spot, 0.0)
        return max(terminal_spot - strike, 0.0)


class OptionsTradingStrategy:
    def __init__(self, config: StrategyConfig | None = None) -> None:
        self.config = config or StrategyConfig()
        self.vol_estimator = EWMAVolatilityEstimator(
            alpha=self.config.ewma_alpha,
            initial_volatility=self.config.initial_volatility,
            min_volatility=self.config.min_volatility,
            max_volatility=self.config.max_volatility,
        )
        self.pricer = MonteCarloOptionPricer(
            simulations=self.config.mc_simulations,
            seed=self.config.mc_seed,
        )

    def update_underlying_price(self, spot: float) -> float:
        return self.vol_estimator.update(spot)

    def price_option(self, spot: float, quote: OptionQuote) -> float:
        return self.pricer.price(
            spot=spot,
            strike=quote.strike,
            volatility=self.vol_estimator.volatility,
            time_to_expiry=quote.time_to_expiry,
            option_type=quote.option_type,
        )

    def generate_trades(
        self,
        spot: float,
        option_quotes: Sequence[OptionQuote],
        portfolio: PortfolioState,
    ) -> List[TradeDecision]:
        decisions: List[TradeDecision] = []
        pending_exposure = portfolio.total_option_exposure()

        for quote in option_quotes:
            fair_price = self.price_option(spot, quote)
            edge = fair_price - quote.market_price
            threshold = self._edge_threshold(quote.market_price)
            current_position = portfolio.option_position(quote.symbol)

            if edge > threshold:
                quantity = self._position_size(edge, current_position, pending_exposure, buy=True)
                if quantity > 0:
                    pending_exposure += quantity
                    decisions.append(
                        TradeDecision(quote.symbol, "BUY", quantity, quote.market_price, fair_price, edge, threshold)
                    )
            elif edge < -threshold:
                quantity = self._position_size(-edge, current_position, pending_exposure, buy=False)
                if quantity > 0:
                    pending_exposure += quantity
                    decisions.append(
                        TradeDecision(quote.symbol, "SELL", quantity, quote.market_price, fair_price, edge, threshold)
                    )

        return decisions

    def hedge_target(self, spot: float, option_quotes: Sequence[OptionQuote], portfolio: PortfolioState) -> int:
        if not self.config.hedge_delta:
            return portfolio.underlying_position

        portfolio_delta = 0.0
        for quote in option_quotes:
            position = portfolio.option_position(quote.symbol)
            if position == 0:
                continue
            portfolio_delta += position * self._approximate_delta(spot, quote)

        return -int(round(portfolio_delta))

    def _edge_threshold(self, market_price: float) -> float:
        vol_adjustment = self.config.edge_threshold_scale * self.vol_estimator.volatility * max(1.0, market_price)
        return max(self.config.min_threshold, vol_adjustment)

    def _position_size(self, edge: float, current_position: int, pending_exposure: int, buy: bool) -> int:
        raw_size = max(1, int(self.config.position_sizing_k * edge))
        capped_size = max(0, int(raw_size * self._inventory_penalty(abs(current_position))))
        direction_limit = self.config.max_option_position - abs(current_position)
        gross_limit = self.config.max_total_option_exposure - pending_exposure
        size = min(capped_size, direction_limit, gross_limit)
        if size <= 0:
            return 0

        next_position = current_position + size if buy else current_position - size
        if abs(next_position) > self.config.max_option_position:
            return 0
        return size

    def _inventory_penalty(self, position_size: int) -> float:
        if position_size >= self.config.max_option_position:
            return 0.0
        if position_size <= self.config.inventory_soft_limit:
            return 1.0

        remaining = self.config.max_option_position - position_size
        range_width = max(1, self.config.max_option_position - self.config.inventory_soft_limit)
        return max(0.1, remaining / range_width)

    def _approximate_delta(self, spot: float, quote: OptionQuote, bump_scale: float = 0.01) -> float:
        bump = max(0.01, spot * bump_scale)
        up_price = self.pricer.price(
            spot + bump,
            quote.strike,
            self.vol_estimator.volatility,
            quote.time_to_expiry,
            quote.option_type,
        )
        down_price = self.pricer.price(
            max(0.01, spot - bump),
            quote.strike,
            self.vol_estimator.volatility,
            quote.time_to_expiry,
            quote.option_type,
        )
        return (up_price - down_price) / (2 * bump)


class Trader:
    def __init__(self) -> None:
        self.config = StrategyConfig(
            underlying_product="VELVETFRUIT_EXTRACT",
            voucher_strikes={
                "VEV_4000": 4000,
                "VEV_4500": 4500,
                "VEV_5000": 5000,
                "VEV_5100": 5100,
                "VEV_5200": 5200,
                "VEV_5300": 5300,
                "VEV_5400": 5400,
                "VEV_5500": 5500,
                "VEV_6000": 6000,
                "VEV_6500": 6500,
            },
            voucher_expiries={
                "VEV_4000": 5.0 / 252.0,
                "VEV_4500": 5.0 / 252.0,
                "VEV_5000": 5.0 / 252.0,
                "VEV_5100": 5.0 / 252.0,
                "VEV_5200": 5.0 / 252.0,
                "VEV_5300": 5.0 / 252.0,
                "VEV_5400": 5.0 / 252.0,
                "VEV_5500": 5.0 / 252.0,
                "VEV_6000": 5.0 / 252.0,
                "VEV_6500": 5.0 / 252.0,
            },
            voucher_types={},
            position_limits={
                "HYDROGEL_PACK": 200,
                "VELVETFRUIT_EXTRACT": 200,
                "VEV_4000": 300,
                "VEV_4500": 300,
                "VEV_5000": 300,
                "VEV_5100": 300,
                "VEV_5200": 300,
                "VEV_5300": 300,
                "VEV_5400": 300,
                "VEV_5500": 300,
                "VEV_6000": 300,
                "VEV_6500": 300,
            },
        )
        self.strategy = OptionsTradingStrategy(self.config)

    def run(self, state: TradingState):
        orders: Dict[str, List[Order]] = {product: [] for product in state.order_depths}
        trader_data = ""
        conversions = 0

        underlying = self._find_underlying_product(state)
        if underlying is None:
            return orders, conversions, trader_data

        spot = self._mid_price(state.order_depths.get(underlying))
        if spot is None:
            return orders, conversions, trader_data

        option_quotes = self._extract_option_quotes(state, underlying)
        if not option_quotes:
            return orders, conversions, trader_data

        self.strategy.update_underlying_price(spot)
        portfolio = PortfolioState(
            option_positions={quote.symbol: state.position.get(quote.symbol, 0) for quote in option_quotes},
            underlying_position=state.position.get(underlying, 0),
        )

        decisions = self.strategy.generate_trades(spot, option_quotes, portfolio)
        for decision in decisions:
            order = self._decision_to_order(decision, state.order_depths.get(decision.symbol), state.position.get(decision.symbol, 0))
            if order is not None:
                orders[decision.symbol].append(order)

        hedge_target = self.strategy.hedge_target(spot, option_quotes, portfolio)
        hedge_order = self._hedge_order(
            product=underlying,
            depth=state.order_depths.get(underlying),
            current_position=state.position.get(underlying, 0),
            target_position=hedge_target,
        )
        if hedge_order is not None:
            orders[underlying].append(hedge_order)

        return orders, conversions, trader_data

    def _extract_option_quotes(self, state: TradingState, underlying: str) -> List[OptionQuote]:
        quotes: List[OptionQuote] = []
        for product, depth in state.order_depths.items():
            if product == underlying or not self._is_option_symbol(product):
                continue

            mid_price = self._mid_price(depth)
            strike = self._strike_for_product(product, state.listings.get(product))
            if mid_price is None or strike is None:
                continue

            quotes.append(
                OptionQuote(
                    symbol=product,
                    strike=strike,
                    market_price=mid_price,
                    time_to_expiry=self.config.voucher_expiries.get(product, self.config.default_time_to_expiry),
                    option_type=self.config.voucher_types.get(product, "call"),
                )
            )
        return quotes

    def _decision_to_order(self, decision: TradeDecision, depth: Optional[OrderDepth], current_position: int) -> Optional[Order]:
        if depth is None:
            return None

        position_limit = self.config.position_limits.get(decision.symbol, self.config.max_option_position)

        if decision.side == "BUY":
            if not depth.sell_orders:
                return None
            best_ask = min(depth.sell_orders)
            available = abs(depth.sell_orders[best_ask])
            capacity = max(0, position_limit - current_position)
            quantity = min(decision.quantity, available, capacity)
            if quantity <= 0:
                return None
            return Order(decision.symbol, best_ask, quantity)

        if not depth.buy_orders:
            return None
        best_bid = max(depth.buy_orders)
        available = depth.buy_orders[best_bid]
        capacity = max(0, position_limit + current_position)
        quantity = min(decision.quantity, available, capacity)
        if quantity <= 0:
            return None
        return Order(decision.symbol, best_bid, -quantity)

    def _hedge_order(
        self,
        product: str,
        depth: Optional[OrderDepth],
        current_position: int,
        target_position: int,
    ) -> Optional[Order]:
        if depth is None or current_position == target_position:
            return None

        position_limit = self.config.position_limits.get(product, 300)
        desired_change = max(-100, min(100, target_position - current_position))

        if desired_change > 0:
            if not depth.sell_orders:
                return None
            best_ask = min(depth.sell_orders)
            available = abs(depth.sell_orders[best_ask])
            capacity = max(0, position_limit - current_position)
            quantity = min(desired_change, available, capacity)
            if quantity <= 0:
                return None
            return Order(product, best_ask, quantity)

        if not depth.buy_orders:
            return None
        best_bid = max(depth.buy_orders)
        available = depth.buy_orders[best_bid]
        capacity = max(0, position_limit + current_position)
        quantity = min(-desired_change, available, capacity)
        if quantity <= 0:
            return None
        return Order(product, best_bid, -quantity)

    def _find_underlying_product(self, state: TradingState) -> Optional[str]:
        if self.config.underlying_product in state.order_depths:
            return self.config.underlying_product

        candidates = [
            product
            for product in state.order_depths
            if not self._is_option_symbol(product) and self._mid_price(state.order_depths[product]) is not None
        ]
        return candidates[0] if candidates else None

    def _is_option_symbol(self, product: str) -> bool:
        upper_product = product.upper()
        return product in self.config.voucher_strikes or any(hint in upper_product for hint in self.config.option_name_hints)

    def _strike_for_product(self, product: str, listing: Any) -> Optional[float]:
        if product in self.config.voucher_strikes:
            return self.config.voucher_strikes[product]

        if listing is not None:
            if isinstance(listing, dict):
                for key in ("strike", "strike_price", "denomination"):
                    value = listing.get(key)
                    if isinstance(value, (int, float)):
                        return float(value)
            else:
                for key in ("strike", "strike_price", "denomination"):
                    value = getattr(listing, key, None)
                    if isinstance(value, (int, float)):
                        return float(value)

        digits = "".join(ch for ch in product if ch.isdigit())
        if digits:
            return float(digits)
        return None

    @staticmethod
    def _mid_price(depth: Optional[OrderDepth]) -> Optional[float]:
        if depth is None or not depth.buy_orders or not depth.sell_orders:
            return None
        best_bid = max(depth.buy_orders)
        best_ask = min(depth.sell_orders)
        return (best_bid + best_ask) / 2.0


def _demo_state() -> TradingState:
    return TradingState(
        timestamp=0,
        traderData="",
        order_depths={
            "HYDROGEL_PACK": OrderDepth(buy_orders={995: 20}, sell_orders={1005: -20}),
            "VELVETFRUIT_EXTRACT": OrderDepth(buy_orders={5090: 30}, sell_orders={5110: -30}),
            "VEV_4000": OrderDepth(buy_orders={1090: 20}, sell_orders={1110: -20}),
            "VEV_4500": OrderDepth(buy_orders={610: 20}, sell_orders={640: -20}),
            "VEV_5000": OrderDepth(buy_orders={230: 20}, sell_orders={250: -20}),
            "VEV_5100": OrderDepth(buy_orders={180: 20}, sell_orders={200: -20}),
            "VEV_5200": OrderDepth(buy_orders={140: 20}, sell_orders={160: -20}),
        },
        position={
            "HYDROGEL_PACK": 0,
            "VELVETFRUIT_EXTRACT": 0,
            "VEV_4000": 0,
            "VEV_4500": 0,
            "VEV_5000": 0,
            "VEV_5100": 0,
            "VEV_5200": 0,
        },
    )


if __name__ == "__main__":
    trader = Trader()
    demo = _demo_state()
    result_orders, conversions, trader_data = trader.run(demo)
    print("orders:", result_orders)
    print("conversions:", conversions)
    print("trader_data:", trader_data)
