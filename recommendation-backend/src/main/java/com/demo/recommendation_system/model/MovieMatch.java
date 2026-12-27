package com.demo.recommendation_system.model;

public record MovieMatch(
        String title,
        String description,
        double match
) {
}
